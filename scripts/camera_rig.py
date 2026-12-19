"""Camera aiming for the scripted scenes. Isaac's Camera looks along +X; euler (0, pitch, yaw) in degrees, pitch positive looks DOWN.
look_at(eye, target) returns (pitch, yaw) so a camera at eye points at target, instead of guessing angles.
Run this file to self-check (CPU only): python camera_rig.py"""
import math


def look_at(eye, target):
    dx, dy, dz = (target[0] - eye[0], target[1] - eye[1], target[2] - eye[2])
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(-dz, math.hypot(dx, dy)))
    return pitch, yaw


def forward(pitch_deg, yaw_deg):
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    return (math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), -math.sin(p))


def floor_hit(eye, pitch_deg, yaw_deg):
    """Where the view centre line meets the floor (z=0), or None if it points up or level."""
    f = forward(pitch_deg, yaw_deg)
    if f[2] >= -1e-6:
        return None
    t = -eye[2] / f[2]
    return (eye[0] + t * f[0], eye[1] + t * f[1])


if __name__ == "__main__":
    cases = {  # name: (eye, target)
        "conveyor": ((2.4, -1.9, 1.6), (0.1, 0.45, 0.05)),
        "dual_arm": ((0.0, -2.8, 1.9), (0.0, 0.35, 0.15)),
        "stack": ((1.6, -1.2, 1.3), (0.55, 0.15, 0.05)),
        "mobile_pick": ((1.6, -4.2, 2.6), (1.0, 0.0, 0.4)),
    }
    for n, (e, t) in cases.items():
        pi, ya = look_at(e, t)
        print(f"{n}: pitch {pi:.1f} yaw {ya:.1f}  centre hits floor at {tuple(round(v, 2) for v in floor_hit(e, pi, ya))}  (target floor point {t[0]}, {t[1]})")
    # old defaults for comparison
    for n, e, pi, ya in [("conveyor old", (2.4, -1.9, 1.6), 62, 140), ("dual old", (0.8, -2.6, 2.0), 58, 90)]:
        print(f"{n}: centre hits floor at {tuple(round(v, 2) for v in floor_hit(e, pi, ya))}")
