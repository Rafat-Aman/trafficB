"""Multi-camera corridor: one stretch of road filmed by several cameras at once, rebuilt in 3D.

First site: New Airport Road on 2026-12-11, three hand-held footbridge cameras (Kuril -> Shewra -> Kurmitola) that
all look along the south-west-bound carriageway, time-matched by the clock tables in dataset11december/time_matched/.

    stabilize   every frame of a hand-held recording -> its recording's reference view (homography)
    consumer    the harvest plug-in that does, in the same decode pass as detection + tracking: stabilisation, the
                best crops of every vehicle (re-identification, colour, thumbnails) and a small browser copy of
                the video
    embedding   the team's ReID network over those crops: one appearance vector per track (GPU stage)

Design notes and results: docs/CORRIDOR.md.
"""
