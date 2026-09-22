"""Quest -> real Reachy 2 teleoperation (built around the TAVIS Quest app protocol).

The package deliberately does not import anything from ``tavis``: TAVIS only
provides the Quest headset app and its TCP protocol, which is re-implemented in
:mod:`reachy2_teleop.quest_stream`.
"""

__version__ = "0.1.0"
