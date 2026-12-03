try:
    from syntax_guard import install_syntax_guard

    install_syntax_guard()
except Exception as exc:  # noqa: BLE001
    print("SYNTAX_GUARD_SKIP", repr(exc), flush=True)
