# Forward-kinematics validation results

Tolerance: position < 0.05 mm, rotation < 0.01 deg.

## Named configurations (PoE vs URDF chain, PoE vs MJCF chain)

| Configuration | q [rad] | TCP position [m] | URDF dp [mm] | URDF dR [deg] | MJCF dp [mm] | MJCF dR [deg] |
|---|---|---|---|---|---|---|
| zero (upper arm up, forearm forward) | [0.000, 0.000, 0.000, 0.000, 0.000] | [0.3914, 0.0000, 0.2265] | 0.0093 | 0.0008 | 0.0115 | 0.0000 |
| pan +45 deg | [0.785, 0.000, 0.000, 0.000, 0.000] | [0.2881, -0.2493, 0.2265] | 0.0093 | 0.0007 | 0.0115 | 0.0000 |
| pan -90 deg | [-1.571, 0.000, 0.000, 0.000, 0.000] | [0.0388, 0.3525, 0.2265] | 0.0089 | 0.0009 | 0.0115 | 0.0000 |
| lift +45 deg | [0.000, 0.785, 0.000, 0.000, 0.000] | [0.3747, 0.0000, -0.0335] | 0.0088 | 0.0008 | 0.0115 | 0.0000 |
| elbow +90 deg | [0.000, 0.000, 1.571, 0.000, 0.000] | [0.0945, 0.0000, -0.0650] | 0.0105 | 0.0007 | 0.0115 | 0.0000 |
| wrist_flex -45 deg | [0.000, 0.000, 0.000, -0.785, 0.000] | [0.3503, 0.0000, 0.3414] | 0.0099 | 0.0007 | 0.0115 | 0.0000 |
| wrist_roll +90 deg | [0.000, 0.000, 0.000, 0.000, 1.571] | [0.3914, -0.0081, 0.2342] | 0.0123 | 0.0008 | 0.0115 | 0.0000 |
| folded / rest-like | [0.000, -1.700, 1.600, 1.200, 0.000] | [0.1529, 0.0000, 0.0030] | 0.0104 | 0.0008 | 0.0115 | 0.0000 |
| reach up | [0.000, -1.200, 0.200, -0.300, 0.000] | [0.0932, 0.0000, 0.4511] | 0.0118 | 0.0007 | 0.0115 | 0.0000 |
| general A | [0.600, 0.500, -0.900, 0.700, 1.100] | [0.3502, -0.2217, 0.2087] | 0.0109 | 0.0008 | 0.0115 | 0.0000 |
| general B | [-1.200, -0.800, 1.300, -1.000, -2.000] | [0.1150, 0.2151, 0.2344] | 0.0110 | 0.0006 | 0.0115 | 0.0000 |
| general C | [1.500, 1.200, 0.400, 0.900, 2.500] | [0.0354, -0.0232, -0.1040] | 0.0120 | 0.0002 | 0.0115 | 0.0000 |

## Random configurations inside joint limits (N = 2000)

Note: the MJCF `gripperframe` site is rotated by a fixed 90.00 deg about tool axis [0.00, -1.00, 0.00] relative to the URDF `gripper_frame_link`. MJCF rotation errors below are computed after removing this single constant offset; it must be configuration independent, which is what the check tests.

| Reference | max position error [mm] | max rotation error [deg] |
|---|---|---|
| URDF chain | 0.0151 | 0.0009 |
| MJCF chain | 0.0115 | 0.0000 |
| Planar closed form (pan = roll = 0, N = 500) | 2.00e-13 | 2.85e-14 |

## Property checks

- max |R^T R - I| and |det R - 1| over 500 samples: 8.33e-16
- pan symmetry FK(q) = exp([S1] q1) FK(q with q1 = 0), max error: 3.30e-16
- point on roll axis invariant under roll: 5.72e-18
- shoulder_lift to elbow_flex axis distance: 116.00 mm (nominal SO-101: 116 mm)
- elbow_flex to wrist_flex axis distance: 135.00 mm (nominal SO-101: 135 mm)

**Overall: PASS**
