def maybe_recover(env, stack, dbg):
    st = dbg.get("stall") if dbg else None
    if not st or not st.get("recover"):
        return None
    try:
        res = env.recover(st)
    except Exception as e:
        res = {"action": "recovery failed: %s: %s" % (type(e).__name__, e), "teleported": False}
    if res.get("teleported"):
        stack.reset_after_teleport()
        if getattr(env, "director", None) is not None and hasattr(env.director, "on_teleport"):
            env.director.on_teleport()
    else:
        stack.supervisor.recovered(stack.supervisor.last_t or 0.0, res.get("action", "recovered"))
    msg = "[stall] recovery: %s" % res.get("action", "?")
    print(msg)
    return msg
