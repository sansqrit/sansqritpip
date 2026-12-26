"""Event streams: replay, checkpoints, deduplication and gap repair (DATA-037 to DATA-040).

    part = replay_kafka("localhost:9092", "orders", 0, start=0)            # Kafka or Redpanda; nothing missing or it raises
    with MqttCollector("localhost", 1883, "plant/#", client_id="c1", store="events.db") as c: ...
    follow_sse("http://host/stream", on_event, resync=fetch_range)           # or follow_websocket("ws://host/stream", ...)
    consume_checkpointed(kafka_source(...), "orders.ckpt", handler)        # continues where the last run stopped

Delivery to your handler is at least once: after a crash the last batch can be seen again, so make the handler idempotent.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError

__all__ = ["Checkpoint", "GapTracker", "MqttCollector", "consume_checkpointed", "follow_sse", "follow_websocket",
           "kafka_source", "replay_kafka"]


def _module(name: str, what: str):
    import importlib
    try:
        return importlib.import_module(name)
    except ImportError:
        raise FeatureNotAvailableError(f"{what} needs the package {name.split('.')[0]}") from None


def _count(value, name: str, least: int = 0) -> int:
    if type(value) is not int or value < least:
        raise ValidationError(f"{name} is a whole number from {least}")
    return value


# ---------------------------------------------------------------- Kafka and Redpanda (DATA-037)
def _consumer(servers: str, topic: str, partition: int, **options):
    kafka = _module("kafka", "reading Kafka and Redpanda")
    _count(partition, "partition")
    consumer = kafka.KafkaConsumer(bootstrap_servers=servers, enable_auto_commit=False, auto_offset_reset="none", **options)
    part = kafka.TopicPartition(topic, partition)
    known = consumer.partitions_for_topic(topic)
    if not known or partition not in known:
        consumer.close()
        raise ValidationError(f"topic {topic!r} has no partition {partition}")
    consumer.assign([part])
    return consumer, part


def _read_range(consumer, part, start: int, end: int, limit: int, seconds: float) -> list[dict[str, Any]]:
    consumer.seek(part, start)
    events: list[dict[str, Any]] = []
    deadline = time.monotonic() + seconds
    while consumer.position(part) < end and len(events) < limit:
        if time.monotonic() > deadline:
            raise VerificationError(f"only reached offset {consumer.position(part)} of {end} in {seconds} s")
        for records in consumer.poll(timeout_ms=500, max_records=min(500, limit - len(events))).values():
            events += [{"offset": r.offset, "key": r.key, "value": r.value, "timestamp_ms": r.timestamp} for r in records if r.offset < end]
    return events[:limit]


def replay_kafka(servers: str, topic: str, partition: int = 0, *, start: int = 0, end: int | None = None, compacted: bool = False,
                 max_events: int = 1_000_000, seconds: float = 60.0, **options) -> dict[str, Any]:
    """Read offsets ``start`` to ``end`` (default: the end now) of one partition again, and prove none is missing."""
    _count(start, "start")
    consumer, part = _consumer(servers, topic, partition, **options)
    try:
        first = consumer.beginning_offsets([part])[part]
        last = consumer.end_offsets([part])[part]
        if start < first:
            raise VerificationError(f"offsets {start} to {first - 1} are no longer kept by the server: events would be lost")
        end = last if end is None else _count(end, "end")
        if not start <= end <= last:
            raise ValidationError(f"end must be between {start} and {last}")
        if end - start > max_events:
            raise ResourceLimitExceeded(f"{end - start} events are more than max_events={max_events}")
        events = _read_range(consumer, part, start, end, max_events, seconds)
    finally:
        consumer.close()
    seen = [e["offset"] for e in events]
    missing = sorted(set(range(start, end)) - set(seen))
    if seen != sorted(set(seen)) or (missing and not compacted):
        raise VerificationError(f"offsets are missing or repeated, first missing: {missing[:5]}")
    digest = hashlib.sha256()
    for e in events:
        for piece in (str(e["offset"]).encode(), e["key"] or b"", e["value"] or b""):
            digest.update(len(piece).to_bytes(8, "big") + piece)
    return {"events": events, "first": start, "next": end, "absent": missing, "checksum": digest.hexdigest()}


def kafka_source(servers: str, topic: str, partition: int = 0, *, seconds: float = 30.0, **options) -> Callable[[int, int], list]:
    """A source for :func:`consume_checkpointed`: positions are offsets. Also for cloud streams that speak Kafka."""
    def source(position: int, limit: int) -> list[tuple[int, dict[str, Any]]]:
        consumer, part = _consumer(servers, topic, partition, **options)
        try:
            first = consumer.beginning_offsets([part])[part]
            if position < first:
                raise VerificationError(f"the checkpoint is at {position} but the server keeps only from {first}: events were lost")
            end = min(consumer.end_offsets([part])[part], position + limit)
            events = _read_range(consumer, part, position, end, limit, seconds) if end > position else []
        finally:
            consumer.close()
        return [(e["offset"] + 1, e) for e in events]

    source.name = f"kafka:{topic}:{partition}"  # type: ignore[attr-defined]
    return source


# ---------------------------------------------------------------- checkpoints (DATA-040)
class Checkpoint:
    """The position in one stream, kept in a small file that is replaced in one step."""

    def __init__(self, path: str | Path, stream: str):
        self.path, self.stream = Path(path), stream

    def load(self) -> int:
        if not self.path.exists():
            return 0
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            stream, position = data["stream"], data["position"]
        except (ValueError, KeyError, TypeError):
            raise VerificationError(f"{self.path} is not a readable checkpoint") from None
        if stream != self.stream:
            raise ValidationError(f"this checkpoint belongs to the stream {stream!r}, not {self.stream!r}")
        return _count(position, "position")

    def save(self, position: int) -> None:
        temporary = self.path.with_name(self.path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump({"stream": self.stream, "position": _count(position, "position")}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, self.path)


def consume_checkpointed(source: Callable[[int, int], list], path: str | Path, handler: Callable[[list], Any], *,
                         stream: str | None = None, batch: int = 100, max_batches: int = 1_000_000) -> dict[str, int]:
    """``source(position, limit)`` returns ``[(next_position, event), ...]``. The position is saved after each handled batch."""
    _count(batch, "batch", 1)
    checkpoint = Checkpoint(path, stream or getattr(source, "name", "stream"))
    position = start = checkpoint.load()
    batches = events = 0
    while batches < max_batches:
        got = source(position, batch)
        if not got:
            break
        following = [p for p, _ in got]
        if following != sorted(set(following)) or following[0] <= position or len(got) > batch:
            raise VerificationError("the source returned positions that do not move forward")
        handler([e for _, e in got])
        position = following[-1]
        checkpoint.save(position)
        batches, events = batches + 1, events + len(got)
    return {"from": start, "to": position, "events": events, "batches": batches}


# ---------------------------------------------------------------- MQTT (DATA-038)
class MqttCollector:
    """Subscribes with a kept session and quality of service 1, reconnects, and stores every event once.

    A message is acknowledged only after it is stored. ``event_id(topic, payload)`` names an event; the default is the
    ``"id"`` field of a JSON payload, else the digest of topic and payload (two equal readings then count as one).
    """

    def __init__(self, host: str, port: int, topic: str, *, client_id: str, store: str | Path,
                 event_id: Callable[[str, bytes], str] | None = None, username: str | None = None,
                 password: str | None = None, tls: bool = False):
        mqtt = _module("paho.mqtt.client", "MQTT")
        if not client_id:
            raise ValidationError("a kept session needs a client id")
        if password is not None and not tls and host not in ("localhost", "127.0.0.1", "::1"):
            raise ValidationError("a password is sent only over TLS")
        self._host, self._port, self._topic, self._event_id = host, port, topic, event_id or self._default_id
        self._db = sqlite3.connect(str(store), check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, topic TEXT, payload BLOB, received REAL)")
        self._db.commit()
        self.stats = {"received": 0, "duplicates": 0, "connects": 0}
        self.subscribed = threading.Event()
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, clean_session=False,
                                   protocol=mqtt.MQTTv311, manual_ack=True)
        if username is not None:
            self._client.username_pw_set(username, password)
        if tls:
            self._client.tls_set()
        self._client.reconnect_delay_set(min_delay=1, max_delay=5)
        self._client.on_connect = self._connected
        self._client.on_subscribe = lambda *a: self.subscribed.set()
        self._client.on_disconnect = lambda *a: self.subscribed.clear()
        self._client.on_message = self._message

    @staticmethod
    def _default_id(topic: str, payload: bytes) -> str:
        try:
            value = json.loads(payload)["id"]
            return f"id:{value}"
        except (ValueError, KeyError, TypeError):
            return hashlib.sha256(topic.encode() + b"\0" + payload).hexdigest()

    def _connected(self, client, userdata, flags, reason, properties=None) -> None:
        if not reason.is_failure:
            self.stats["connects"] += 1
            client.subscribe(self._topic, qos=1)

    def _message(self, client, userdata, message) -> None:
        key = self._event_id(message.topic, message.payload)
        with self._lock:
            added = self._db.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?)",
                                     (key, message.topic, message.payload, time.time())).rowcount
            self._db.commit()
            self.stats["received"] += 1
            self.stats["duplicates"] += 1 - added
        client.ack(message.mid, message.qos)

    def start(self) -> "MqttCollector":
        self._client.connect_async(self._host, self._port, keepalive=30)
        self._client.loop_start()
        return self

    def wait_ready(self, seconds: float = 10.0) -> None:
        if not self.subscribed.wait(seconds):
            raise VerificationError(f"no subscription at {self._host}:{self._port} within {seconds} s")

    def events(self) -> list[tuple[str, str, bytes]]:
        with self._lock:
            return [tuple(r) for r in self._db.execute("SELECT id, topic, payload FROM events ORDER BY rowid")]

    def stop(self) -> None:
        self._client.disconnect()
        self._client.loop_stop()
        with self._lock:
            self._db.close()

    __enter__ = start

    def __exit__(self, *exc) -> None:
        self.stop()


# ---------------------------------------------------------------- WebSocket and server-sent events (DATA-039)
class GapTracker:
    """Puts numbered events in order: repeats are dropped, holes are fetched with ``resync(first, last)`` or refused."""

    def __init__(self, resync: Callable[[int, int], Sequence[dict]] | None = None, *, next_seq: int = 0, max_gap: int = 10_000):
        self.resync, self.next_seq, self.max_gap = resync, _count(next_seq, "next_seq"), max_gap
        self.stats = {"delivered": 0, "repeated": 0, "gaps": 0, "recovered": 0}

    def accept(self, event: dict) -> list[dict]:
        seq = event.get("seq") if isinstance(event, dict) else None
        if type(seq) is not int or seq < 0:
            raise VerificationError("every event needs a whole number 'seq'")
        if seq < self.next_seq:
            self.stats["repeated"] += 1
            return []
        out: list[dict] = []
        if seq > self.next_seq:
            first, last = self.next_seq, seq - 1
            self.stats["gaps"] += 1
            if self.resync is None or last - first + 1 > self.max_gap:
                raise VerificationError(f"events {first} to {last} are missing and are not fetched again")
            out = list(self.resync(first, last))
            if [e.get("seq") for e in out] != list(range(first, last + 1)):
                raise VerificationError(f"resynchronising did not return events {first} to {last}")
            self.stats["recovered"] += len(out)
        out.append(event)
        self.next_seq = seq + 1
        self.stats["delivered"] += len(out)
        return out


def _follow(open_stream: Callable[[int], Iterable[str]], on_event, tracker: GapTracker, until: int | None, attempts: int, errors) -> dict[str, int]:
    failures = connections = 0
    while until is None or tracker.next_seq < until:
        before = tracker.next_seq
        try:
            connections += 1
            for text in open_stream(tracker.next_seq):
                try:
                    event = json.loads(text)
                except ValueError:
                    raise VerificationError("the stream sent something that is not JSON") from None
                for ready in tracker.accept(event):
                    on_event(ready)
                if until is not None and tracker.next_seq >= until:
                    break
        except errors:
            pass
        if until is None or tracker.next_seq < until:
            failures = 0 if tracker.next_seq > before else failures + 1
            if failures >= attempts:
                if until is None:
                    break
                raise VerificationError(f"the stream stopped at event {tracker.next_seq}, wanted {until}")
            time.sleep(min(0.1 * 2 ** failures, 5.0))
    return {**tracker.stats, "next_seq": tracker.next_seq, "connections": connections}


def follow_sse(url: str, on_event: Callable[[dict], Any], *, resync=None, next_seq: int = 0, until: int | None = None,
               attempts: int = 5, seconds: float = 30.0, max_line: int = 1 << 20) -> dict[str, int]:
    """Read server-sent events whose data is JSON with ``seq``; reconnects with ``Last-Event-ID``."""
    if not url.startswith(("http://", "https://")):
        raise ValidationError("give an http or https address")

    def open_stream(position: int):
        headers = {"Accept": "text/event-stream"}
        if position:
            headers["Last-Event-ID"] = str(position - 1)
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=seconds) as response:
            data: list[str] = []
            while line := response.readline(max_line + 1):
                if len(line) > max_line:
                    raise ResourceLimitExceeded("a line of the stream is too long")
                text = line.decode("utf-8").rstrip("\r\n")
                if text.startswith("data:"):
                    data.append(text[5:].removeprefix(" "))
                    if len(data) > 1000:
                        raise ResourceLimitExceeded("an event of the stream has too many lines")
                elif not text and data:
                    yield "\n".join(data)
                    data = []

    return _follow(open_stream, on_event, GapTracker(resync, next_seq=next_seq), until, attempts, (OSError,))


def follow_websocket(url: str, on_event: Callable[[dict], Any], *, resync=None, next_seq: int = 0, until: int | None = None,
                     attempts: int = 5, seconds: float = 30.0) -> dict[str, int]:
    """Read JSON events with ``seq`` from a WebSocket; after connecting it sends ``{"resume_from": n}``."""
    client = _module("websockets.sync.client", "WebSocket streams")
    exceptions = _module("websockets.exceptions", "WebSocket streams")

    def open_stream(position: int):
        with client.connect(url, open_timeout=seconds, max_size=1 << 20) as socket:
            socket.send(json.dumps({"resume_from": position}))
            while True:
                yield socket.recv(timeout=seconds)

    return _follow(open_stream, on_event, GapTracker(resync, next_seq=next_seq), until, attempts,
                   (OSError, TimeoutError, exceptions.WebSocketException))
