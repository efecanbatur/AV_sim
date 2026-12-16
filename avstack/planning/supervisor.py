import math

KINDS = ("light", "crosswalk", "yield", "follow", "aeb", "other")

def classify(reason):
    r = reason or ""
    if r.startswith("EMERGENCY"):
        return "aeb"
    if "red light" in r or "yellow light" in r:
        return "light"
    if "crosswalk" in r:
        return "crosswalk"
    if r.startswith("yield"):
        return "yield"
    if r.startswith("follow"):
        return "follow"
    return "other"


class StallSupervisor:
    def __init__(self, cfg):
        self.c = cfg
        self.reset()

    def reset(self):
        self.anchor = None    
        self.kind_time = {} 
        self.said = -1            
        self.level = 0
        self.tally = {} 
        self.log = []  
        self.last_t = None
        self.n_recoveries = 0
        self.hold = None 

    def _dominant(self):
        if not self.kind_time:
            return "other"
        return max(self.kind_time.items(), key=lambda kv: kv[1])[0]

    def _patience(self, kind):
        p = self.c.patience
        return float(p.get(kind, p.get("other", 20.0)))

    def _end_episode(self, t, how):
        if self.anchor is None:
            return
        dur = t - self.anchor[0]
        if dur >= float(self.c.diagnose_after):
            self.log.append({"t": round(self.anchor[0], 1), "seconds": round(dur, 1),
                             "kind": self._dominant(), "level": self.level, "end": how})

    def update(self, t, x, y, v, reason, beh_reason="", aeb=False):
        c = self.c
        dt = 0.0 if self.last_t is None else max(0.0, min(t - self.last_t, 0.5))
        self.last_t = t
        kind = classify(reason)
        if v < 0.3:
            self.tally[kind] = self.tally.get(kind, 0.0) + dt

        if self.anchor is None:
            self.anchor = (t, x, y)
        moved = math.hypot(x - self.anchor[1], y - self.anchor[2])
        if moved > float(c.progress_dist):
            if self.level >= 1:
                self.hold = (self._dominant(), t + float(c.relax_hold))
            self._end_episode(t, "moving again")
            self.anchor = (t, x, y)
            self.kind_time, self.said, self.level = {}, -1, 0
        else:
            self.kind_time[kind] = self.kind_time.get(kind, 0.0) + dt

        stalled = t - self.anchor[0]
        dom = self._dominant()
        patience = self._patience(dom)
        level = 0
        if stalled > patience:
            level = 1
        if stalled > patience + float(c.recover_extra):
            level = 2
        self.level = max(self.level, level)

        stage = -1           
        if stalled > float(c.diagnose_after):
            stage = 0
        if self.level >= 1:
            stage = self.level
        msg = None
        if stage > self.said:
            self.said = stage
            if stage == 0:
                msg = ("[stall] no progress for %.0f s. Reason: %s%s. Behaviour: %s."
                       % (stalled, reason, " (AEB active)" if aeb else "", beh_reason or "-"))
            elif stage == 1:
                msg = ("[stall] %.0f s without progress (%s). Relaxing the rules for this stop: %s."
                       % (stalled, dom, self._relax_text(dom)))
            else:
                msg = "[stall] %.0f s without progress (%s)." % (stalled, dom)

        relax = self.relax_for(dom) if self.level >= 1 else None
        if relax is None and self.hold is not None:
            if t < self.hold[1]:
                relax = self.relax_for(self.hold[0])
            else:
                self.hold = None
        return {"stalled": stalled, "level": self.level, "kind": dom, "relax": relax,
                "recover": self.level >= 2, "message": msg}

    @staticmethod
    def _relax_text(kind):
        return {"light": "a red light that does not change is treated as broken",
                "crosswalk": "continue if no movement occurs near the crossing",
                "yield": "no more yielding to objects that are not about to enter the path",
                "follow": "passing the standing car without waiting for a clear gain"}.get(
                    kind, "pass and yield rules relaxed")

    def relax_for(self, kind):
        c = self.c
        return {"overtake": kind in ("follow", "other"),
                "yield": kind in ("crosswalk", "yield", "other"),
                "light": kind == "light",
                "speed": float(c.relax_speed),
                "conflict_t": float(c.relax_conflict_t)}

    def recovered(self, t, what):
        self._end_episode(t, what)
        self.n_recoveries += 1
        self.hold = None
        self.anchor = None
        self.kind_time, self.said, self.level = {}, -1, 0

    def summary(self):
        return {"stood_still_seconds": {k: round(v, 1) for k, v in sorted(self.tally.items(), key=lambda kv: -kv[1])},
                "recoveries": self.n_recoveries, "stalls": self.log[-20:]}
