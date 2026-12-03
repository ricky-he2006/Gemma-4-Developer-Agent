try:
    from asymmetric_hook import install_asymmetric_hook

    install_asymmetric_hook()
except Exception as exc:  # noqa: BLE001
    print("ASYMMETRIC_HOOK_SKIP", repr(exc), flush=True)
