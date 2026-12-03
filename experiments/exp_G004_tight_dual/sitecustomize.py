"""Auto-install clean-tree SequentialAgent hook when this dir is on PYTHONPATH."""
try:
    from clean_tree_hook import install_clean_tree_hook

    install_clean_tree_hook()
except Exception as exc:  # noqa: BLE001 — never break agent boot
    print("G004_CLEAN_TREE_HOOK_SKIP", repr(exc), flush=True)
