from perception.world_model import ObjectWorldModel


class HybridPerception:
    """Compatibility wrapper for the YOLOE-backed world model.

    The previous Florence fallback has been removed. YOLOE + ByteTrack is
    the sole source of live detections and object identities.
    """

    def __init__(self):
        self.world = ObjectWorldModel()
        print("Perception world model ready (YOLOE + ByteTrack).")

    def update_fast(self, detections):
        return self.world.update_fast(detections)

    def get_objects(self):
        return self.world.snapshot()

    def close(self):
        return None
