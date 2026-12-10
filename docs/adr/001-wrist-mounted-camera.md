# ADR-001: Mount the camera on the dorsal wrist, not in the palm

Status: accepted · Date: 10-2026 (decided during initial design)

## Context

Vision needs a camera on the hand that looks along the grasp axis during the reach, so the object is visible, unoccluded, and whole in the frame before the hand reaches it. Two mounting positions fit that requirement.

## Options considered

1. **Palm.** Closest to the object at contact. But the camera is exposed to the objects being grasped, so the lens can be scratched or knocked, and the object and fingers cover the view during the grasp itself.
2. **Dorsal wrist (top of the wrist).** The lens is protected from contact with objects and is not covered by the grasp. The view is slightly farther from the object, and the backs of the extended fingers appear in the lower part of the frame during the reach.

## Decision

Mount the camera on the dorsal wrist, looking forward over the back of the hand toward the object.

## Consequences

- The camera and its mount are not damaged by routine grasping.
- Training images must match this viewpoint: captured from above the wrist, looking forward toward the object, at reach distance (20–50 cm).
- The extended fingers occupy part of the frame during the reach. They flex away from the camera when the hand closes, so they leave the view at that point.
- Revisit if the fingers cover too much of the frame during real reaches.
