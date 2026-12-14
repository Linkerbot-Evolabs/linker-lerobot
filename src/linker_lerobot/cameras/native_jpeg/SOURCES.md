# Native JPEG publisher provenance

`src/jpeg_publisher.cpp` is an independent ROS 2 implementation of the bounded
worker queue and JPEG encoding path used by Bernd Pfrommer's image-transport
publisher (Apache-2.0). The original copyright/license header is retained in the
source; `LICENSE` supplies the Apache-2.0 text.

The ROS package/class, explicit parameters, bounded queue and deterministic
shutdown are Linker changes. No internal framework source is copied and no
runtime dependency exists.
