# Time-matched traffic videos

The shared timeline starts at **12:25:05 Dhaka time (UTC+06:00) on December 11, 2026** and runs for **22:41.261**. The same playback position represents the same estimated time at Kuril, Shewra, and Kurmitola.

## Open the videos

- For tracking software or a video editor, use the three MP4 files in each [matched window](matched_windows/). The files in each folder start at the same whole-second Dhaka time and have the same duration.
- For the complete recordings, open [Kuril](kuril.edl), [Shewra](shewra.edl), and [Kurmitola](kurmitola.edl) in mpv. Seek to the same elapsed time in each player. The wall-clock subtitle displays Dhaka time, and **No recording** marks gaps. Keep each EDL with its subtitle file, the gap clip, and the `recordings/` folder. [mpv EDL documentation](https://github.com/mpv-player/mpv/blob/master/DOCS/edl-mpv.rst#edl-files)

| Matched window | Dhaka time | Duration |
| --- | --- | ---: |
| [01](matched_windows/01_122718/) | 12:27:18–12:28:23 | 1:05 |
| [02](matched_windows/02_122921/) | 12:29:21–12:35:08 | 5:47 |
| [03](matched_windows/03_123743/) | 12:37:43–12:41:38 | 3:55 |
| [04](matched_windows/04_124430/) | 12:44:30–12:45:14 | 0:44 |

The files in `recordings/` are byte-for-byte copies of the seven inputs. The window MP4s copy the source video and audio streams. They retain the original resolution, frame timing, and orientation.

## Timing and frame lookup

Kuril uses the embedded camera start timecodes **12:26:21**, **12:29:21**, and **12:44:30**. The wristwatch ran about 28–29 seconds ahead of those timecodes. Shewra's phone readings refine the embedded start times within their recorded seconds. Kurmitola uses the Dhaka clock shown in the footage. Its MP4 creation timestamps are close to the recording ends.

- [Timeline](timeline.csv) lists recording and gap boundaries, the timing reference for each clip, and the embedded timecode where present.
- [Frame index](frames.csv) maps each original frame's presentation timestamp to the shared timeline and Dhaka time. Use these timestamps to compare detections across cameras with different frame rates.
- [Matched windows index](matched_windows.csv) records the window boundaries and the small frame-alignment correction for each MP4. Add `playback_to_timeline_correction_s` and `start_timeline_s` to an MP4 presentation timestamp to look up its shared timeline position.
- [Clock observations](clock_anchors.csv) records the filmed clock readings and the final clip placement. For a clock second change, the two source timestamps bracket the change.

The embedded Kuril timecodes have whole-second precision. The recorded clock references do not independently establish frame-accurate synchronization across the cameras.
