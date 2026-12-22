"""Pair-wide defaults for legacy studies and explicit per-arm limits for full cycles."""

from ahd.contracts import check

ARMS = ("native", "enhanced")


def arm_limits(cfg, arm):
    check(arm in ARMS, "unknown arm")
    if "arm_limits" in cfg:
        return cfg["arm_limits"][arm]
    return dict(budget=cfg.get("spec", cfg)["budget"], generations=cfg["settings"]["generations"])


def validate_limits(c):
    if "arm_limits" not in c:
        return
    check(c["method"] in ("reevo", "hercules", "eoh"), "unexpected arm-specific protocol")
    check(
        c["policy"]["branches"] == 5 and c["policy"]["groups"] == 2, "expected two five-way groups"
    )
    limits = c["arm_limits"]
    check(set(limits) == set(ARMS), "both arms require limits")
    for item in limits.values():
        check(
            set(item) == {"budget", "generations"}
            and all(type(v) is int and v > 0 for v in item.values()),
            "invalid arm limits",
        )
    check(max(x["budget"] for x in limits.values()) == c["budget"], "pair budget ceiling")
    check(
        max(x["generations"] for x in limits.values()) == c["settings"]["generations"],
        "pair generation ceiling",
    )


def settings_for(cfg, arm):
    return dict(cfg["settings"], generations=arm_limits(cfg, arm)["generations"])
