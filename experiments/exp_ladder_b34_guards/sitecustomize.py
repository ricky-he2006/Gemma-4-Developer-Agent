try:
    from guards import install_guards

    install_guards()
except Exception as exc:  # noqa: BLE001
    print("GUARDS_SKIP", repr(exc), flush=True)
