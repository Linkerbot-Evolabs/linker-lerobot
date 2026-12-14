# DECXIN UVC capture provenance

This package is a ROS 2 integration of the BSD-licensed `usb_cam` capture code
(Bosch / Evan Flynn). The BSD LICENSE and original copyright notices are
retained. The internal baseline hash manifest is not distributed in the public
tree.

The stereo split, serial discovery, timestamp handling and explicit
`stereo_calibration_file` parameter are Linker changes. No internal framework
source is copied and no internal framework package is imported or linked at
runtime.

No camera calibration numbers are bundled. Import the matching serial
calibration files as user configuration; use the placeholders
`HEAD_SERIAL`, `LEFT_SERIAL` and `RIGHT_SERIAL` in local configuration.
