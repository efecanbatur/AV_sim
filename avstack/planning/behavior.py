import numpy as np

class BehaviorPlanner:
    def __init__(self, cfg, ego_half_length, ego_half_width):
        self.c = cfg
        self.hl = ego_half_length
        self.hw = ego_half_width
        self.reset()

    def reset(self):
        self.target = 0
        self.origin = 0
        self.last_change = -1e9
        self.state = "keep"
        self.reason = "route lane"
        self.v_pot = {}
        self._want = (None, 0.0)   # intention
        self._seen = {}            # track id 

    def _with_memory(self, t, s0, obstacles):
        c = self.c
        now = {o["id"] for o in obstacles}
        out = list(obstacles)
        for o in obstacles:
            if o.get("hits", 0) >= c.min_track_hits and (o["s"] - s0) > c.memory_min_range \
                    and o.get("kind") != "pedestrian":
                self._seen[o["id"]] = (o, t)
        for i in list(self._seen):
            o, t_seen = self._seen[i]
            age = t - t_seen
            if i in now:
                continue
            if age > c.memory_time:
                del self._seen[i]
                continue
            g = dict(o)
            g["s"] = o["s"] + max(o["v_s"], 0.0) * age
            if g["s"] - s0 < 0.5 * c.memory_min_range:
                del self._seen[i]       
                continue
            if any(abs(q["s"] - g["s"]) < 6.0 and abs(q["d"] - g["d"]) < 2.0 for q in obstacles):
                continue               
            g["ghost"] = True
            out.append(g)
        return out

    def _confirmed(self, t, key):
        k, since = self._want
        if k != key:
            self._want = (key, t)
            since = t
        return (t - since) >= self.c.confirm_time

    def _no_intent(self):
        self._want = (None, 0.0)

    @staticmethod
    def _centre(profile, s, j):
        if j < 0:
            return -profile.left_offset_at(s)
        if j > 0:
            return profile.right_offset_at(s)
        return 0.0

    def _members(self, obstacles, centre, width):
        out = []
        for o in obstacles:
            if o.get("hits", 99) < self.c.min_track_hits:
                continue  
            if o.get("kind") == "pedestrian":
                continue 
            lo, hi = o["d"] - o["half_wid"], o["d"] + o["half_wid"]
            overlap = min(hi, centre + width / 2.0) - max(lo, centre - width / 2.0)
            if overlap > self.c.lane_overlap:
                out.append(o)
        return out

    def _front_rear(self, members, s0):
        front, rear = None, None
        for o in members:
            gap_f = (o["s"] - o["half_len"]) - (s0 + self.hl)
            gap_r = (s0 - self.hl) - (o["s"] + o["half_len"])
            if gap_f >= -0.5:
                if front is None or gap_f < front[0]:
                    front = (gap_f, o)
            elif gap_r >= -0.5:
                if rear is None or gap_r < rear[0]:
                    rear = (gap_r, o)
            else:

                if front is None or -1.0 < front[0]:
                    front = (min(gap_f, -0.5), o)
        return front, rear

    def _v_pot(self, front, v_cap, horizon):
        c = self.c
        if front is None or front[0] > c.lookahead:
            return v_cap
        gap, o = front
        v_lead = max(o["v_s"], 0.0) if o["moving"] else 0.0
        if v_lead >= v_cap:
            return v_cap
        d_follow = c.d_min + c.follow_time * v_lead
        t_c = float(np.clip(max(gap - d_follow, 0.0) / (v_cap - v_lead), 0.0, horizon))
        return float((v_cap * t_c + v_lead * (horizon - t_c)) / horizon)

    def _safe(self, members, s0, v, scale=1.0):
        c = self.c
        T = c.merge_time
        v = max(v, 2.0)
        for o in members:
            if abs(o["s"] - s0) < self.hl + o["half_len"] + c.alongside_margin * scale:
                return False
            v_o = o["v_s"]
            s_o = o["s"] + v_o * T
            s_e = s0 + v * T
            if o["s"] >= s0:  
                gap = (s_o - o["half_len"]) - (s_e + self.hl)
                need = c.gap_min + c.t_front * v + max(0.0, v - v_o) ** 2 / (2.0 * c.comfort_decel)
            else:
                gap = (s_e - self.hl) - (s_o + o["half_len"])
                v_r = max(v_o, 0.0)
                need = c.gap_min + c.t_rear * v_r + max(0.0, v_r - v) ** 2 / (2.0 * c.comfort_decel)
            if gap < need * scale:
                return False
        return True

    def decide(self, t, s0, d0, v, v_cap, profile, obstacles, stops, relax=None):
        c = self.c
        W = profile.width_at(s0)
        cur = self._nearest_lane(profile, s0, d0)
        obstacles = self._with_memory(t, s0, obstacles)

        if self.target != cur:
            centre_t = self._centre(profile, s0, self.target)
            if abs(d0 - centre_t) < c.arrive_tol:
                self._finish(t, cur_new=self.target)
                cur = self.target
            else:
                origin_c = self._centre(profile, s0, self.origin)
                crossed = abs(d0 - origin_c) > 0.4 * W
                members = self._members(obstacles, centre_t, W)
                if not crossed and not self._safe(members, s0, v, scale=0.6):
                    self.target, self.state = self.origin, "keep"
                    self.reason = "abort lane change: target lane no longer clear"
                    return self._out(profile, s0, cur)
                return self._out(profile, s0, cur)

        centre_cur = self._centre(profile, s0, cur)
        front_cur, _ = self._front_rear(self._members(obstacles, centre_cur, W), s0)
        horizon = float(np.clip(self._passing_distance(front_cur, v_cap) / max(v_cap, 1.0),
                                c.horizon_time, c.horizon_max))
        lanes = {}
        for j in (cur - 1, cur, cur + 1):
            if j < -1 or j > 1:
                continue
            if j != cur and not self._available(profile, s0, cur, j):
                continue
            centre = self._centre(profile, s0, j)
            members = self._members(obstacles, centre, W)
            front, rear = self._front_rear(members, s0)
            lanes[j] = {"members": members, "front": front, "rear": rear,
                        "v_pot": self._v_pot(front, v_cap, horizon), "centre": centre}
        self.v_pot = {j: round(l["v_pot"], 1) for j, l in lanes.items()}

        v_cur = lanes[cur]["v_pot"]
        dwell_ok = (t - self.last_change) >= c.min_dwell
        d_junc = profile.next_junction(s0, c.junction_lookahead)
        red = [s - s0 for s, is_stop in stops if is_stop and s > s0 - 1.0]
        stop_ahead = min(red) if red else None
        pref = 0

        if cur != pref:
            j = cur + (1 if pref > cur else -1)
            urgent = d_junc is not None and d_junc < c.return_before_junction
            if j in lanes and (dwell_ok or urgent):
                L = lanes[j]
                follower = self._fast_follower(lanes[cur], v)
                if self._safe(L["members"], s0, v):
                    if urgent:
                        return self._start(t, cur, j, "return to route lane before the junction", profile, s0)
                    if follower:
                        return self._start(t, cur, j, "make way for faster traffic", profile, s0)
                    if L["v_pot"] >= v_cur - c.return_slack:
                        if self._confirmed(t, "return"):
                            return self._start(t, cur, j, "keep right: lane is clear", profile, s0)
                        self.reason = "passing"
                        return self._out(profile, s0, cur)
            self._no_intent()
            self.reason = "passing"
            return self._out(profile, s0, cur)

        impeded = v_cur < v_cap - c.impeded_margin
        j = cur - 1  # left only: no passing on the right
        if impeded and dwell_ok and j in lanes:
            L = lanes[j]
            need = self._passing_distance(lanes[cur]["front"], v_cap)
            relaxed = bool(relax and relax.get("overtake"))
            static_lead = relaxed or self._parked_lead(lanes[cur]["front"], d_junc, stop_ahead)
            room_junction = static_lead or d_junc is None or d_junc > need + c.junction_clearance
            room_stop = static_lead or stop_ahead is None or stop_ahead > need + c.junction_clearance

            gain_ok = L["v_pot"] >= v_cur + c.overtake_gain and L["v_pot"] >= c.overtake_min_ratio * v_cap
            if relaxed and L["v_pot"] >= v_cur + 1.0:
                gain_ok = True
            if not (room_junction and room_stop):
                self.reason = "follow: no room to pass before the junction"
            elif not gain_ok:
                self.reason = "follow: other lane is no faster"
            elif v < c.min_change_speed and not static_lead:
                self.reason = "follow: too slow to change lanes"
            elif not self._safe(L["members"], s0, v):
                self.reason = "follow: left lane not clear"
            elif not self._confirmed(t, "overtake"):
                self.reason = "follow: checking the left lane"
            else:
                return self._start(t, cur, j, "overtake slower traffic", profile, s0)
            self._no_intent() if self.reason != "follow: checking the left lane" else None
        elif not impeded:
            self.reason = "route lane"
        if not (impeded and dwell_ok and j in lanes):
            self._no_intent()
        return self._out(profile, s0, cur)


    def _passing_distance(self, front, v_cap):
        c = self.c
        if front is None:
            return c.pass_min_distance
        gap, o = front
        v_lead = max(o["v_s"], 0.0) if o["moving"] else 0.0
        closing = max(v_cap - v_lead, 2.0)
        t_pass = (max(gap, 0.0) + 2.0 * o["half_len"] + 2.0 * c.pass_clear) / closing + 2.0 * c.lane_change_time
        return float(min(v_cap * t_pass, 250.0))

    def _parked_lead(self, front, d_junc, stop_ahead):
        if front is None:
            return False
        gap, o = front
        if o["moving"] or o.get("kind") == "pedestrian" or gap > self.c.lookahead:
            return False
        beyond = self.hl + max(gap, 0.0) + 2.0 * o["half_len"]       # distance to its front end
        for d in (d_junc, stop_ahead):
            if d is not None and d - beyond < self.c.parked_clear:
                return False
        return True

    def _fast_follower(self, lane, v):
        rear = lane["rear"]
        if rear is None:
            return False
        gap, o = rear
        return gap < self.c.follower_range and (o["v_s"] - v) > self.c.follower_closing

    def _nearest_lane(self, profile, s0, d0):
        best, best_e = 0, 1e9
        for j in (-1, 0, 1):
            e = abs(d0 - self._centre(profile, s0, j))
            if e < best_e:
                best, best_e = j, e
        return best

    def _available(self, profile, s0, cur, j):
        c = self.c

        if (cur, j) in ((0, -1), (-1, 0)):
            flag = "left_ok"
        elif (cur, j) in ((0, 1), (1, 0)):
            flag = "right_ok"
        else:
            return False  
        return profile.run_length(s0, flag, c.min_lane_run) >= c.min_lane_run

    def _start(self, t, cur, j, why, profile, s0):
        self.origin, self.target = cur, j
        self.last_change = t
        self.state = "left" if j < cur else "right"
        self.reason = why
        return self._out(profile, s0, cur)

    def _finish(self, t, cur_new):
        self.origin = self.target = cur_new
        self.last_change = t
        self.state = "keep"
        self.reason = "route lane" if cur_new == 0 else "in passing lane"

    def _out(self, profile, s0, cur):
        return {
            "target": self.target, "current": cur, "state": self.state, "reason": self.reason,
            "d_target": self._centre(profile, s0, self.target),
            "d_current": self._centre(profile, s0, cur), "v_pot": dict(self.v_pot),
        }
