# Contributing

## A change to this repository

1. Branch from the newest release branch.
2. Add a test that fails without your change. Do not delete or weaken an existing assertion to make it pass.
3. Run `python -m pytest`, and `python tools/build_api_index.py` if you added public names.
4. Do not commit generated builds, secrets, personal or customer data.
5. Open a pull request. CI must pass; a maintainer reviews the code and what it claims.

## A plugin, kept in your own repository

Start from [`examples/external_plugin`](examples/external_plugin). A plugin declares its functions, its compiler passes
and a test case (contract) for each in `sansqrit_plugin.json`. Install it and run the check:

```text
pip install ./examples/external_plugin
python tools/check_contribution.py acme.sum
```

It passes when the manifest is valid, the licence is declared, the plugin loads and every contract is confirmed.
The check uses a temporary approval key: it tests behaviour and is **not** a review. A Python plugin runs with the full
rights of the program that loads it. For code you do not want to trust, ship a WebAssembly plugin instead
(`sansqrit.wasm_a46`), which gets numbers in, numbers out and nothing else.
