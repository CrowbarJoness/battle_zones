"""Interactive battle viewer for battle_zones (pygame).

    python battle_viewer.py

or from your own code:

    from battle_viewer import play
    play("qmix_hard", "random_policy", setting="hard", seed=0)

Each of red / blue is either a name (see policy_loader.py: policies/<name>.py or
policies/<name>.pt) or a ready object with act(obs) -> one int per row of obs (N,13,13,7).
Optional hooks: reset() is called before the episode; if act() has an `ids` parameter it
receives the agent names of the rows (for policies with per-agent memory).

Keys: SPACE play/pause | LEFT/RIGHT step | PGUP/PGDN +-10 | HOME/END first/last
      UP/DOWN speed x2 / x0.5 | F fullscreen toggle | ESC or Q quit
Mouse: click/drag the bar under the map to seek; hover an agent while paused.
"""
import inspect
import math

import numpy as np
import pygame

import battle_zones as bz
from battle_zones.env import ATTACK_OFFSETS, MIRROR_ACTION, MOVE_OFFSETS, VIEW_RADIUS
from battle_zones.render import BG, BLUE_AGENT, GREEN_ZONE, RED_AGENT, RED_ZONE, WALL
from policy_loader import get_policy, TorchPolicy

MAX_HP = 10.0
rgb = lambda c: tuple(int(v) for v in c)
C_BG, C_RZ, C_GZ, C_WALL = rgb(BG), rgb(RED_ZONE), rgb(GREEN_ZONE), rgb(WALL)
C_WIN = (250, 250, 250)
TEAM_COL = [rgb(RED_AGENT), rgb(BLUE_AGENT)]  # index 0 = red, 1 = blue


# ----------------------------------------------------------------- recording
def team_actions(env, obs, policy, team):
    ids = [a for a in env.agents if a.startswith(team)]
    if not ids:
        return {}
    batch = np.stack([obs[a] for a in ids])
    if "ids" in inspect.signature(policy.act).parameters:  # stateful policies: row -> agent name
        acts = policy.act(batch, ids=ids)
    else:
        acts = policy.act(batch)
    return dict(zip(ids, map(int, acts)))


def snapshot(env):
    """Alive agents of both teams: global ids, team (0 red / 1 blue), (x, y), raw HP."""
    ids, team, xy, hp = [], [], [], []
    for t, h in enumerate(env.handles):
        if env.env.get_num(h) == 0:
            continue
        alive = env.env.get_alive(h)
        view, _ = env.env.get_observation(h)
        n = int(np.sum(alive))
        ids.append(env.env.get_agent_id(h)[alive])
        team.append(np.full(n, t))
        xy.append(env.env.get_pos(h)[alive].reshape(n, 2))
        hp.append(view[alive, VIEW_RADIUS, VIEW_RADIUS, 2] * MAX_HP)
    if not ids:
        return dict(ids=np.zeros(0, int), team=np.zeros(0, int),
                    xy=np.zeros((0, 2), int), hp=np.zeros(0), act={})
    return dict(ids=np.concatenate(ids), team=np.concatenate(team),
                xy=np.concatenate(xy), hp=np.concatenate(hp), act={})


def record(red, blue, setting="hard", seed=0, **env_kwargs):
    """Play one episode. frames[t] = state after t steps; frames[t]['act'][id] = the
    policy action chosen at frame t (applied in the step t -> t+1)."""
    red, blue = (get_policy(p) if isinstance(p, str) else p for p in (red, blue))
    for p in (red, blue):
        if hasattr(p, "reset"):  # clear memory of stateful policies
            p.reset()
    env = bz.parallel_env(setting, **env_kwargs)
    obs, _ = env.reset(seed=seed)
    name2id = {n: i for i, n in enumerate(env.possible_agents)}
    frames = []
    while env.agents:
        fr = snapshot(env)
        acts = team_actions(env, obs, red, "red") | team_actions(env, obs, blue, "blue")
        fr["act"] = {name2id[a]: u for a, u in acts.items()}
        frames.append(fr)
        obs, *_ = env.step(acts)
    frames.append(snapshot(env))
    print(env.get_stats())
    return frames, env


def describe(u, team):
    """Policy action u (blue's is in its mirrored frame) -> text in world directions."""
    if u is None:
        return "-"
    e = int(MIRROR_ACTION[u]) if team else u
    if e < 13:
        dx, dy = MOVE_OFFSETS[e]
        kind = "stay" if (dx, dy) == (0, 0) else f"move ({dx:+d},{dy:+d})"
    else:
        dx, dy = ATTACK_OFFSETS[e - 13]
        kind = f"attack ({dx:+d},{dy:+d})"
    return f"{u}: {kind}"


# -------------------------------------------------------------------- viewer
class Viewer:
    HEADER, FOOTER = 70, 40

    def __init__(self, frames, env, cell=30, fullscreen=True):
        self.frames, self.env, self.cell_max = frames, env, cell
        self.n, self.T = env.map_size, len(frames)
        self.t, self.playing, self.speed = 0, True, 8.0
        self.fullscreen, self.dirty = fullscreen, True
        pygame.init()
        pygame.display.set_caption("Battle viewer")
        self.f_big = pygame.font.SysFont(None, 64)
        self.f = pygame.font.SysFont(None, 26)
        self.set_mode()

    # layout ---------------------------------------------------------------
    def set_mode(self):
        if self.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode((1400, 900), pygame.RESIZABLE)
        self.layout()

    def layout(self):
        sw, sh = self.screen.get_size()
        self.cell = max(4, min(self.cell_max, (sh - self.HEADER - self.FOOTER) // self.n))
        self.mpx = self.cell * self.n
        self.ox, self.oy = (sw - self.mpx) // 2, self.HEADER
        self.scene = pygame.Surface((sw, sh))
        self.map_surf = pygame.Surface((self.mpx, self.mpx))
        self.trail = pygame.Surface((self.mpx, self.mpx), pygame.SRCALPHA)
        self.slider = pygame.Rect(self.ox, self.oy + self.mpx + 6, self.mpx, 10)
        self.build_background()
        self.dirty = True

    def build_background(self):
        c, n, e = self.cell, self.n, self.env
        bg = pygame.Surface((self.mpx, self.mpx))
        bg.fill(C_BG)
        for y in range(n):
            for x in range(n):
                col = C_RZ if e.red_mask[y, x] else C_GZ if e.green_mask[y, x] else None
                if col:
                    pygame.draw.rect(bg, col, (x * c, y * c, c, c))
        grid = tuple(int(v * 0.93) for v in C_BG)
        for i in range(n + 1):
            pygame.draw.line(bg, grid, (i * c, 0), (i * c, self.mpx))
            pygame.draw.line(bg, grid, (0, i * c), (self.mpx, i * c))
        for y, x in zip(*np.nonzero(e._walls)):
            pygame.draw.rect(bg, C_WALL, (x * c, y * c, c, c))
        self.bg = bg

    # drawing --------------------------------------------------------------
    def draw_hp(self, m, x0, y0, sq, hp):
        """20 pieces of 0.5 HP, grouped in 5 segments of 2 HP (= one hit)."""
        pad, gap = max(1, sq // 14), (1 if sq >= 20 else 0)
        inner = sq - 2 * pad
        seg = (inner - 4 * gap) / 5
        pc = seg / 4
        bh = max(3, round(sq * 0.2))
        by = y0 + sq - pad - bh
        pygame.draw.rect(m, (15, 15, 15), (x0 + pad, by - 1, inner, bh + 2))
        for s in range(5):
            for p in range(4):
                i = 4 * s + p
                left = x0 + pad + s * (seg + gap) + p * pc
                l, r = round(left), round(left + pc)
                col = (255, 255, 255) if hp > i * 0.5 + 1e-9 else (80, 80, 80)
                pygame.draw.rect(m, col, (l, by, max(1, r - l), bh))

    def draw_trail(self, a, b, col):
        """Fading dots from the new cell b back to the old cell a, shifted sideways."""
        c = self.cell
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        sx, sy = -dy / L * 0.22 * c, dx / L * 0.22 * c
        for k in range(6, 0, -1):  # far (faint) first, near (strong) last
            f = k / 7
            x = (b[0] + (a[0] - b[0]) * f + 0.5) * c + sx
            y = (b[1] + (a[1] - b[1]) * f + 0.5) * c + sy
            r = max(2, int(c * 0.3 * (1 - 0.5 * f)))
            pygame.draw.circle(self.trail, (*col, int(150 * (1 - f))), (int(x), int(y)), r)

    def draw_map(self):
        t, c, m = self.t, self.cell, self.map_surf
        fr = self.frames[t]
        prev = self.frames[t - 1] if t else None
        prev_xy = {int(i): (int(p[0]), int(p[1])) for i, p in zip(prev["ids"], prev["xy"])} if prev else {}
        last = prev["act"] if prev else {}
        m.blit(self.bg, (0, 0))

        self.trail.fill((0, 0, 0, 0))
        for i, tm, p in zip(fr["ids"], fr["team"], fr["xy"]):
            q, cur = prev_xy.get(int(i)), (int(p[0]), int(p[1]))
            if q is not None and q != cur:
                self.draw_trail(q, cur, TEAM_COL[tm])
        m.blit(self.trail, (0, 0))

        sq = c - 2
        for tm, p, hp in zip(fr["team"], fr["xy"], fr["hp"]):
            x0, y0 = int(p[0]) * c + 1, int(p[1]) * c + 1
            pygame.draw.rect(m, TEAM_COL[tm], (x0, y0, sq, sq))
            self.draw_hp(m, x0, y0, sq, hp)

        for i, tm, p in zip(fr["ids"], fr["team"], fr["xy"]):  # attack arms
            u = last.get(int(i))
            if u is None:
                continue
            e = int(MIRROR_ACTION[u]) if tm else u
            if e < 13:
                continue
            dx, dy = ATTACK_OFFSETS[e - 13]
            L = math.hypot(dx, dy)
            sx = (p[0] + 0.5) * c - dy / L * 0.2 * c
            sy = (p[1] + 0.5) * c + dx / L * 0.2 * c
            end = (sx + dx * 0.8 * c, sy + dy * 0.8 * c)
            w = max(2, c // 8)
            pygame.draw.line(m, (0, 0, 0), (sx, sy), end, w + 2)
            pygame.draw.line(m, TEAM_COL[tm], (sx, sy), end, w)

        if prev:  # agents that died during this step
            alive_now = set(fr["ids"].tolist())
            for i, tm, p in zip(prev["ids"], prev["team"], prev["xy"]):
                if int(i) not in alive_now:
                    cx, cy, r = (p[0] + 0.5) * c, (p[1] + 0.5) * c, c * 0.3
                    pygame.draw.line(m, TEAM_COL[tm], (cx - r, cy - r), (cx + r, cy + r), 3)
                    pygame.draw.line(m, TEAM_COL[tm], (cx - r, cy + r), (cx + r, cy - r), 3)

    def draw_scene(self):
        s, fr = self.scene, self.frames[self.t]
        s.fill(C_WIN)
        self.draw_map()
        s.blit(self.map_surf, (self.ox, self.oy))

        nr, nb = int(np.sum(fr["team"] == 0)), int(np.sum(fr["team"] == 1))
        parts = [(str(nr), TEAM_COL[0]), (" vs ", (40, 40, 40)), (str(nb), TEAM_COL[1])]
        surfs = [self.f_big.render(txt, True, col) for txt, col in parts]
        x = self.ox + (self.mpx - sum(a.get_width() for a in surfs)) // 2
        for a in surfs:
            s.blit(a, (x, (self.HEADER - a.get_height()) // 2))
            x += a.get_width()

        pygame.draw.rect(s, (200, 200, 200), self.slider)
        done = self.slider.w * self.t // max(1, self.T - 1)
        pygame.draw.rect(s, (60, 60, 60), (self.slider.x, self.slider.y, done, self.slider.h))
        state = "PLAYING" if self.playing else "PAUSED"
        txt = (f"step {self.t}/{self.T - 1}   {self.speed:g} steps/s   {state}   |   "
               "SPACE play/pause  LEFT/RIGHT step  PGUP/PGDN +-10  UP/DOWN speed  F fullscreen  ESC quit")
        s.blit(self.f.render(txt, True, (60, 60, 60)), (self.ox, self.slider.bottom + 6))

    def tooltip(self):
        mx, my = pygame.mouse.get_pos()
        c = self.cell
        x, y = (mx - self.ox) // c, (my - self.oy) // c
        if not (0 <= x < self.n and 0 <= y < self.n):
            return
        fr = self.frames[self.t]
        hit = np.flatnonzero((fr["xy"][:, 0] == x) & (fr["xy"][:, 1] == y))
        if not hit.size:
            return
        k = hit[0]
        i, tm = int(fr["ids"][k]), int(fr["team"][k])
        last = self.frames[self.t - 1]["act"].get(i) if self.t else None
        lines = [f"{self.env.possible_agents[i]}  (id {i})", f"cell ({x}, {y})",
                 f"HP {fr['hp'][k]:.1f} / {MAX_HP:g}",
                 f"last: {describe(last, tm)}", f"next: {describe(fr['act'].get(i), tm)}"]
        pygame.draw.rect(self.screen, (255, 200, 0), (self.ox + x * c, self.oy + y * c, c, c), 2)
        surfs = [self.f.render(l, True, (255, 255, 255)) for l in lines]
        w, h = max(a.get_width() for a in surfs) + 16, len(surfs) * 22 + 12
        sw, sh = self.screen.get_size()
        bx, by = min(mx + 18, sw - w), min(my + 18, sh - h)
        pygame.draw.rect(self.screen, (25, 25, 25), (bx, by, w, h))
        pygame.draw.rect(self.screen, TEAM_COL[tm], (bx, by, w, h), 2)
        for r, a in enumerate(surfs):
            self.screen.blit(a, (bx + 8, by + 6 + r * 22))

    # control --------------------------------------------------------------
    def go(self, t, pause=True):
        self.t = max(0, min(self.T - 1, t))
        self.playing = self.playing and not pause
        self.dirty = True

    def seek_mouse(self, mx):
        self.go(round((mx - self.slider.x) / self.slider.w * (self.T - 1)))

    def run(self):
        clock, acc, seeking = pygame.time.Clock(), 0.0, False
        while True:
            dt = clock.tick(60) / 1000
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    return
                elif ev.type == pygame.VIDEORESIZE:
                    self.screen = pygame.display.get_surface()
                    self.layout()
                elif ev.type == pygame.KEYDOWN:
                    k = ev.key
                    if k in (pygame.K_ESCAPE, pygame.K_q):
                        return
                    elif k == pygame.K_SPACE:
                        if not self.playing and self.t == self.T - 1:
                            self.t = 0
                        self.playing, self.dirty = not self.playing, True
                    elif k == pygame.K_RIGHT:
                        self.go(self.t + 1)
                    elif k == pygame.K_LEFT:
                        self.go(self.t - 1)
                    elif k == pygame.K_PAGEDOWN:
                        self.go(self.t + 10)
                    elif k == pygame.K_PAGEUP:
                        self.go(self.t - 10)
                    elif k == pygame.K_HOME:
                        self.go(0)
                    elif k == pygame.K_END:
                        self.go(self.T - 1)
                    elif k == pygame.K_UP:
                        self.speed, self.dirty = min(64.0, self.speed * 2), True
                    elif k == pygame.K_DOWN:
                        self.speed, self.dirty = max(0.25, self.speed / 2), True
                    elif k == pygame.K_f:
                        self.fullscreen = not self.fullscreen
                        self.set_mode()
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    if self.slider.inflate(0, 20).collidepoint(ev.pos):
                        seeking = True
                        self.seek_mouse(ev.pos[0])
                elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                    seeking = False
                elif ev.type == pygame.MOUSEMOTION and seeking:
                    self.seek_mouse(ev.pos[0])

            if self.playing:
                acc += dt * self.speed
                steps, acc = int(acc), acc % 1
                if steps:
                    self.t = min(self.t + steps, self.T - 1)
                    self.dirty = True
                    if self.t == self.T - 1:
                        self.playing = False

            if self.dirty:
                self.draw_scene()
                self.dirty = False
            self.screen.blit(self.scene, (0, 0))
            if not self.playing:
                self.tooltip()
            pygame.display.flip()


def play(red, blue, setting="hard", seed=0, cell=30, fullscreen=True, **env_kwargs):
    frames, env = record(red, blue, setting, seed, **env_kwargs)
    Viewer(frames, env, cell, fullscreen).run()
    pygame.quit()

if __name__ == "__main__":
    play(TorchPolicy("base_policy_hard.pt"), "heuristic1", setting="easy", seed=0)
