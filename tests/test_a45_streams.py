"""DATA-037 to DATA-040: replay, deduplication, gap repair and resume."""
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sansqrit.errors import ValidationError, VerificationError
from sansqrit.streams_a45 import (Checkpoint, GapTracker, MqttCollector, consume_checkpointed, follow_sse, follow_websocket,
                                  kafka_source, replay_kafka)
from servers_a45 import server, until


def events(first, last):
    return [{"seq": i, "v": i * i} for i in range(first, last + 1)]


def test_gap_tracker():
    t = GapTracker(events)
    assert t.accept({"seq": 0, "v": 0}) and t.accept({"seq": 0, "v": 0}) == []
    assert [e["seq"] for e in t.accept({"seq": 4, "v": 16})] == [1, 2, 3, 4]
    assert t.stats == {"delivered": 5, "repeated": 1, "gaps": 1, "recovered": 3}
    for resync in (None, lambda a, b: [], lambda a, b: events(a, b - 1), lambda a, b: events(a + 1, b + 1)):
        with pytest.raises(VerificationError):
            GapTracker(resync).accept({"seq": 3})
    for bad in ({}, {"seq": -1}, {"seq": "1"}, [1], {"seq": True}):
        with pytest.raises(VerificationError):
            GapTracker(events).accept(bad)
    with pytest.raises(VerificationError):
        GapTracker(events, max_gap=5).accept({"seq": 7})


def test_server_sent_events_with_holes_and_broken_connections():
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            start = int(self.headers.get("Last-Event-ID", -1)) + 1
            asked.append(start)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for e in events(start, start + 9):
                if e["seq"] not in (4, 5, 17):  # lost on the way
                    self.wfile.write(f": note\ndata: {json.dumps(e)}\n\n".encode())
            # then the connection ends

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        got = []
        stats = follow_sse(f"http://127.0.0.1:{httpd.server_address[1]}/", got.append, resync=events, until=35)
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert got == events(0, 34) and stats["gaps"] == 2 and stats["recovered"] == 3 and stats["connections"] >= 4 and asked[1] == 10
    with pytest.raises(VerificationError):
        follow_sse("http://127.0.0.1:9/", got.append, until=1, attempts=2, seconds=2)
    with pytest.raises(ValidationError):
        follow_sse("file:///etc/passwd", got.append)


def test_websocket_with_holes_and_broken_connections():
    pytest.importorskip("websockets")
    from websockets.sync.server import serve

    def handler(connection):
        start = json.loads(connection.recv())["resume_from"]
        for e in events(start, start + 6):
            if e["seq"] != start + 2 or start == 0:
                connection.send(json.dumps(e))
        connection.close()

    with serve(handler, "127.0.0.1", 0) as ws:
        threading.Thread(target=ws.serve_forever, daemon=True).start()
        got = []
        stats = follow_websocket(f"ws://127.0.0.1:{ws.socket.getsockname()[1]}", got.append, resync=events, until=30)
        ws.shutdown()
    assert got == events(0, 29) and stats["gaps"] >= 1 and stats["connections"] > 2


def test_resume_from_the_checkpoint_after_a_crash(tmp_path):
    log = list(range(95))
    source = lambda position, limit: [(i + 1, log[i]) for i in range(position, min(position + limit, len(log)))]
    seen, fail = [], [True]

    def handler(batch):
        if 40 in batch and fail.pop() if fail else False:
            raise RuntimeError("stopped in the middle")
        seen.extend(batch)

    path = tmp_path / "s.ckpt"
    with pytest.raises(RuntimeError):
        consume_checkpointed(source, path, handler, batch=10)
    assert Checkpoint(path, "stream").load() == 40 and seen == log[:40]
    assert consume_checkpointed(source, path, handler, batch=10) == {"from": 40, "to": 95, "events": 55, "batches": 6}
    assert seen == log and consume_checkpointed(source, path, handler, batch=10)["events"] == 0
    with pytest.raises(ValidationError):
        consume_checkpointed(source, path, handler, stream="another")
    with pytest.raises(VerificationError):
        consume_checkpointed(lambda p, n: [(p, "stuck")], tmp_path / "t.ckpt", handler)
    path.write_text("half a file")
    with pytest.raises(VerificationError):
        consume_checkpointed(source, path, handler)


def test_kafka_replay_and_resume(tmp_path):
    address = server("SANSQRIT_KAFKA")
    kafka = pytest.importorskip("kafka")
    from kafka.admin import KafkaAdminClient, NewTopic
    topic = "t" + uuid.uuid4().hex
    admin = until(lambda: KafkaAdminClient(bootstrap_servers=address))
    admin.create_topics([NewTopic(topic, num_partitions=2, replication_factor=1)])
    producer = kafka.KafkaProducer(bootstrap_servers=address, acks="all")
    for i in range(2500):
        producer.send(topic, value=str(i).encode(), key=b"k", partition=1)
    producer.flush()
    first = until(lambda: replay_kafka(address, topic, 1))
    assert [int(e["value"]) for e in first["events"]] == list(range(2500)) and first["absent"] == []
    assert replay_kafka(address, topic, 1)["checksum"] == first["checksum"]
    middle = replay_kafka(address, topic, 1, start=1000, end=1500)
    assert [e["offset"] for e in middle["events"]] == list(range(1000, 1500))
    assert replay_kafka(address, topic, 0)["events"] == []
    seen = []
    source = kafka_source(address, topic, 1)
    consume_checkpointed(source, tmp_path / "k.ckpt", seen.extend, batch=700, max_batches=2)
    consume_checkpointed(source, tmp_path / "k.ckpt", seen.extend, batch=700)
    assert [e["offset"] for e in seen] == list(range(2500))
    admin.delete_records({kafka.TopicPartition(topic, 1): 100})
    with pytest.raises(VerificationError):
        replay_kafka(address, topic, 1, start=0)
    with pytest.raises(VerificationError):
        source(0, 10)
    with pytest.raises(ValidationError):
        replay_kafka(address, topic, 9)
    admin.delete_topics([topic])
    admin.close()
    producer.close()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_mqtt_reconnects_and_stores_each_event_once(tmp_path):
    binary = os.environ.get("SANSQRIT_MOSQUITTO") or shutil.which("mosquitto")
    if not binary:
        server("SANSQRIT_MOSQUITTO")
    paho = pytest.importorskip("paho.mqtt.client")
    port = _free_port()
    conf = tmp_path / "m.conf"
    conf.write_text(f"listener {port} 127.0.0.1\nallow_anonymous true\npersistence true\npersistence_location {tmp_path.as_posix()}/\n")

    def broker():
        with open(tmp_path / "broker.log", "ab") as log:
            process = subprocess.Popen([binary, "-c", str(conf)], stdout=log, stderr=log)
        try:
            until(lambda: socket.create_connection(("127.0.0.1", port), 1).close(), 20)
        except OSError:
            process.kill()
            pytest.fail(f"the broker did not start (exit {process.wait(10)}): {(tmp_path / 'broker.log').read_text(errors='replace')[-1500:]}")
        return process

    def publish(numbers):
        client = paho.Client(paho.CallbackAPIVersion.VERSION2, protocol=paho.MQTTv311)
        client.connect("127.0.0.1", port)
        client.loop_start()
        for i in numbers:
            client.publish("plant/line1", json.dumps({"id": i, "t": 20.5}), qos=1).wait_for_publish(10)
        client.disconnect()
        client.loop_stop()

    running = broker()
    try:
        topic_store = tmp_path / "events.db"
        collector = MqttCollector("127.0.0.1", port, "plant/#", client_id="c-" + uuid.uuid4().hex[:8], store=topic_store).start()
        collector.wait_ready(20)
        publish(range(20))
        publish(range(10, 20))  # sent twice
        until(lambda: len(collector.events()) == 20 or 1 / 0, 20)
        running.terminate()  # the broker goes away and comes back with the kept session
        running.wait(10)
        running = broker()
        publish(range(20, 40))
        until(lambda: len(collector.events()) == 40 or 1 / 0, 60)
        assert [json.loads(p)["id"] for _, _, p in collector.events()] == list(range(40))
        assert collector.stats["connects"] >= 2 and collector.stats["duplicates"] >= 10
        collector.stop()
    finally:
        running.terminate()
        running.wait(10)


def test_mqtt_refuses_unsafe_settings(tmp_path):
    pytest.importorskip("paho.mqtt.client")
    with pytest.raises(ValidationError):
        MqttCollector("broker.example", 1883, "a", client_id="c", store=tmp_path / "a.db", username="u", password="p")
    with pytest.raises(ValidationError):
        MqttCollector("127.0.0.1", 1883, "a", client_id="", store=tmp_path / "a.db")
    assert MqttCollector._default_id("t", b'{"id": 3}') == "id:3" and MqttCollector._default_id("t", b"x") != MqttCollector._default_id("u", b"x")
