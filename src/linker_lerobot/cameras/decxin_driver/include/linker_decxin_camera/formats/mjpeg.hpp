// Copyright 2023 Evan Flynn
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the Evan Flynn nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.


#ifndef USB_CAM__FORMATS__MJPEG_HPP_
#define USB_CAM__FORMATS__MJPEG_HPP_
///
/// @file Most of this code follows the example provided by ffmpeg:
///
/// https://www.ffmpeg.org/doxygen/5.1/decode__video_8c_source.html
/// https://www.ffmpeg.org/doxygen/4.0/decode__video_8c_source.html
///

#include <chrono>
#include <fstream>
#include <iostream>
#include <string>


extern "C" {
#define __STDC_CONSTANT_MACROS  // Required for libavutil
#include <libavcodec/avcodec.h>
#include "libavutil/imgutils.h"
#include "libavformat/avformat.h"
#include "libavutil/error.h"
#include "libavutil/log.h"
#include "libavutil/hwcontext.h"
#include "linux/videodev2.h"
#include "libswscale/swscale.h"
}

// libjpeg-turbo: fast CPU MJPEG→RGB direct decode
#include <jpeglib.h>
#include <setjmp.h>

#include "linker_decxin_camera/formats/pixel_format_base.hpp"
#include "linker_decxin_camera/formats/utils.hpp"
#include "linker_decxin_camera/formats/av_pixel_format_helper.hpp"

#ifdef HAS_NPP
#include <cuda_runtime.h>
#include <nppi_color_conversion.h>
#endif

#ifdef HAS_NVJPEG
#include <cuda_runtime.h>
#include <nvjpeg.h>

// Convert nvjpeg status code to human-readable string for diagnostics
static const char * nvjpeg_status_str(nvjpegStatus_t s)
{
  switch (s) {
    case NVJPEG_STATUS_SUCCESS:          return "SUCCESS";
    case NVJPEG_STATUS_NOT_INITIALIZED:  return "NOT_INITIALIZED";
    case NVJPEG_STATUS_INVALID_PARAMETER:return "INVALID_PARAMETER";
    case NVJPEG_STATUS_BAD_JPEG:         return "BAD_JPEG";
    case NVJPEG_STATUS_JPEG_NOT_SUPPORTED: return "JPEG_NOT_SUPPORTED";
    case NVJPEG_STATUS_ALLOCATOR_FAILURE:return "ALLOCATOR_FAILURE";
    case NVJPEG_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
    case NVJPEG_STATUS_ARCH_MISMATCH:   return "ARCH_MISMATCH";
    case NVJPEG_STATUS_INTERNAL_ERROR:   return "INTERNAL_ERROR";
    default:                             return "UNKNOWN";
  }
}
#endif


namespace linker_decxin_camera
{
namespace formats
{

class MJPEG2RGB : public pixel_format_base
{
public:
  explicit MJPEG2RGB(const format_arguments_t & args = format_arguments_t())
  : pixel_format_base(
      "mjpeg2rgb",
      V4L2_PIX_FMT_MJPEG,
      linker_decxin_camera::constants::RGB8,
      3,
      8,
      true),
    m_width(args.width),
    m_height(args.height),
    m_avcodec(nullptr),
    m_avparser(nullptr),
    m_avframe_device(av_frame_alloc()),
    m_avframe_cpu(nullptr),
    m_avframe_rgb(av_frame_alloc()),
    m_avoptions(NULL),
    m_hw_device_ctx(nullptr),
    m_sws_context(nullptr),
    m_averror_str(reinterpret_cast<char *>(malloc(AV_ERROR_MAX_STRING_SIZE)))
  {
    m_format_args = args;  // store for runtime fallback
    m_is_tegra = isTegraPlatform();

    // ── MJPEG decoder mode selection ─────────────────────────────────
    // UVC_MJPEG_DECODER env var (or format_arguments_t::mjpeg_decoder):
    //   "native_hw" — native HW decoder (NVIDIA: nvjpeg; others: reserved)
    //                 fallback: turbo → ffmpeg sw
    //   "ffmpeg_hw" — ffmpeg HW decoder (NVIDIA: mjpeg_cuvid; others: reserved)
    //                 fallback: turbo → ffmpeg sw
    //   "turbo"     — libjpeg-turbo (CPU)
    //                 fallback: ffmpeg sw
    //   "ffmpeg_sw" — ffmpeg software decoder (codec name: mjpeg)
    //                 no fallback, error + exit on failure
    //   empty/"auto" → default to "native_hw"
    std::string decoder_mode = args.mjpeg_decoder;
    if (decoder_mode.empty() || decoder_mode == "auto") {
      decoder_mode = "native_hw";
    }
    m_decoder_mode = decoder_mode;

    if (decoder_mode == "native_hw") {
      // Native HW decoder: platform-specific
      if (isNvidiaPlatform()) {
#ifdef HAS_NVJPEG
        // nvjpeg: direct MJPEG→RGB via CUDA.
        // On Tegra SoC (Thor), DEFAULT backend may fail with ALLOCATOR_FAILURE
        // due to unified memory allocator differences.
        // Fix: init_nvjpeg() tries DEFAULT→HYBRID fallback automatically;
        //      convert() also has runtime recovery (DEFAULT→HYBRID on first failure).
        if (isNvjpegSafe()) {
          m_decode_engine = DecodeEngine::NVJPEG;
        } else {
          std::cerr << "[MJPEG2RGB] nvjpeg unsafe on this GPU (CC>=12.0), trying mjpeg_cuvid" << std::endl;
          const AVCodec * c = avcodec_find_decoder_by_name("mjpeg_cuvid");
          m_decode_engine = c ? DecodeEngine::MJPEG_CUVID : DecodeEngine::TURBO_JPEG;
        }
#else
        // HAS_NVJPEG not compiled: try mjpeg_cuvid as native HW fallback
        {
          const AVCodec * c = avcodec_find_decoder_by_name("mjpeg_cuvid");
          m_decode_engine = c ? DecodeEngine::MJPEG_CUVID : DecodeEngine::TURBO_JPEG;
        }
#endif
      } else {
        // TODO: non-NVIDIA platform native HW decoder (e.g., Rockchip, Amlogic)
        m_decode_engine = DecodeEngine::TURBO_JPEG;
      }
    } else if (decoder_mode == "ffmpeg_hw") {
      // ffmpeg HW decoder: platform-specific ffmpeg codec
      if (isNvidiaPlatform()) {
        const AVCodec * c = avcodec_find_decoder_by_name("mjpeg_cuvid");
        m_decode_engine = c ? DecodeEngine::MJPEG_CUVID : DecodeEngine::TURBO_JPEG;
      } else {
        // TODO: non-NVIDIA SoC ffmpeg HW MJPEG decoder
        // e.g., avcodec_find_decoder_by_name("mjpeg_rkmpp") for Rockchip
        m_decode_engine = DecodeEngine::TURBO_JPEG;
      }
    } else if (decoder_mode == "turbo") {
      m_decode_engine = DecodeEngine::TURBO_JPEG;
    } else if (decoder_mode == "ffmpeg_sw") {
      m_decode_engine = DecodeEngine::FFMPEG_SW;
    } else {
      std::cerr << "[MJPEG2RGB] Unknown UVC_MJPEG_DECODER='" << decoder_mode
                << "', defaulting to native_hw" << std::endl;
      m_decode_engine = DecodeEngine::TURBO_JPEG;  // safe default
    }

    std::cerr << "[MJPEG2RGB] Decoder mode='" << decoder_mode << "' → engine="
              << static_cast<int>(m_decode_engine) << std::endl;

    // ── Initialize selected decode engine ────────────────────────────
    bool init_ok = false;
    try {
      init_engine(m_decode_engine, args);
      init_ok = true;
    } catch (const std::exception & e) {
      std::cerr << "[MJPEG2RGB] Init failed: " << e.what() << std::endl;
    }

    // ── Init-time fallback chain ─────────────────────────────────────
    if (!init_ok) {
      if (m_decode_engine == DecodeEngine::NVJPEG ||
          m_decode_engine == DecodeEngine::MJPEG_CUVID) {
        // native/ffmpeg_hw failed → turbo
        std::cerr << "[MJPEG2RGB] HW init failed, fallback to turbo JPEG" << std::endl;
        m_decode_engine = DecodeEngine::TURBO_JPEG;
        m_gpu_rgb_size = static_cast<size_t>(args.width * args.height * 3);
        try { init_engine(m_decode_engine, args); init_ok = true; }
        catch (const std::exception & e) {
          std::cerr << "[MJPEG2RGB] turbo also failed: " << e.what() << std::endl;
        }
      }
      if (!init_ok && m_decode_engine == DecodeEngine::TURBO_JPEG) {
        // turbo failed → ffmpeg sw
        std::cerr << "[MJPEG2RGB] turbo failed, fallback to ffmpeg sw" << std::endl;
        m_decode_engine = DecodeEngine::FFMPEG_SW;
        try { init_engine(m_decode_engine, args); init_ok = true; }
        catch (const std::exception & e) {
          throw std::runtime_error(
            std::string("[MJPEG2RGB] All decoders failed, last error: ") + e.what());
        }
      }
    }

    // ── Common: pre-allocate RGB frame for paths that need it ────────
    ensure_avframe_rgb(args);
  }

  ~MJPEG2RGB()
  {
    if (m_averror_str) {
      free(m_averror_str);
    }
    if (m_avoptions) {
      free(m_avoptions);
    }
    if (m_avcodec_context) {
      avcodec_free_context(&m_avcodec_context);
    }
    if (m_avframe_device) {
      av_frame_free(&m_avframe_device);
    }
    if (m_avframe_cpu) {
      av_frame_free(&m_avframe_cpu);
    }
    if (m_avframe_rgb) {
      av_frame_free(&m_avframe_rgb);
    }
    if (m_avparser) {
      av_parser_close(m_avparser);
    }

    if (m_sws_context) {
      sws_freeContext(m_sws_context);
    }
    if (m_hw_device_ctx) {
      av_buffer_unref(&m_hw_device_ctx);
    }
#ifdef HAS_NPP
    if (m_gpu_rgb_buf) {
      cudaFree(m_gpu_rgb_buf);
    }
    if (!m_is_tegra) {
      // dGPU: pinned buffers allocated with cudaHostAlloc
      if (m_pinned_in_buf) {
        cudaFreeHost(m_pinned_in_buf);
      }
      if (m_pinned_out_buf) {
        cudaFreeHost(m_pinned_out_buf);
      }
    } else {
      // Tegra: input buffer allocated with regular malloc
      if (m_pinned_in_buf) {
        free(m_pinned_in_buf);
      }
    }
    if (m_npp_stream_ctx.hStream) {
      cudaStreamDestroy(m_npp_stream_ctx.hStream);
    }
#endif
#ifdef HAS_NVJPEG
    cleanup_nvjpeg();
#endif
  }

  void convert(const char * & src, char * & dest, const int & bytes_used) override
  {
    m_result = 0;
#ifdef UVC_DECODE_DEBUG
    auto t_total_start = std::chrono::steady_clock::now();
#endif

    switch (m_decode_engine) {
      // ── Path 1: nvjpeg — direct MJPEG→RGB ──────────────────────
#ifdef HAS_NVJPEG
      case DecodeEngine::NVJPEG:
      {
#ifdef UVC_DECODE_DEBUG
        auto t0 = std::chrono::steady_clock::now();
#endif
        // Ensure nvjpeg output buffer is large enough
        if (static_cast<size_t>(bytes_used) > m_nvjpeg_buf_size) {
          if (m_nvjpeg_buf) free(m_nvjpeg_buf);
          m_nvjpeg_buf_size = static_cast<size_t>(bytes_used) * 2;
          m_nvjpeg_buf = malloc(m_nvjpeg_buf_size);
        }
        memcpy(m_nvjpeg_buf, src, bytes_used);

        nvjpegImage_t nvimg;
        nvimg.channel[0] = m_nvjpeg_rgb_buf;
        nvimg.pitch[0] = m_width * 3;

        nvjpegStatus_t status = nvjpegDecode(
          m_nvjpeg_handle, m_nvjpeg_state,
          static_cast<const unsigned char *>(m_nvjpeg_buf), bytes_used,
          NVJPEG_OUTPUT_RGB, &nvimg, nullptr);
        if (status != NVJPEG_STATUS_SUCCESS) {
          std::cerr << "[MJPEG2RGB] nvjpegDecode failed: " << status
                    << " (" << nvjpeg_status_str(status) << ")"
#ifdef HAS_NVJPEG
                    << " [backend=" << m_nvjpeg_active_backend << "]"
#endif
                    << std::endl;
          // Runtime recovery: if DEFAULT backend fails with ALLOCATOR_FAILURE,
          // try recreating with HYBRID backend (fixes Thor SoC unified memory issue)
#ifdef HAS_NVJPEG
          if (status == NVJPEG_STATUS_ALLOCATOR_FAILURE &&
              m_nvjpeg_active_backend == "DEFAULT" && !m_nvjpeg_hybrid_tried)
          {
            std::cerr << "[MJPEG2RGB] ALLOCATOR_FAILURE → recreating with HYBRID backend" << std::endl;
            if (recreate_nvjpeg_hybrid()) {
              m_nvjpeg_hybrid_tried = true;
              m_decode_fail_count = 0;
              return;  // retry this frame with HYBRID
            }
          }
#endif
          if (++m_decode_fail_count > 3) { fallback_decode_engine(); }
          return;
        }
        m_decode_fail_count = 0;
#ifdef UVC_DECODE_DEBUG
        auto t1 = std::chrono::steady_clock::now();
#endif
        // nvjpeg outputs to GPU memory (cudaMalloc); copy to host dest
        if (!m_is_tegra) {
          // dGPU: explicit D2H copy via CUDA runtime
          cudaMemcpy(dest, m_nvjpeg_rgb_buf, m_gpu_rgb_size, cudaMemcpyDeviceToHost);
        } else {
          // Tegra: unified memory, CPU can directly read GPU buffer
          memcpy(dest, m_nvjpeg_rgb_buf, m_gpu_rgb_size);
        }
#ifdef UVC_DECODE_DEBUG
        auto t2 = std::chrono::steady_clock::now();
        auto us = [](auto a, auto b) {
          return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
        };
        std::cerr << "[DEBUG][MJPEG2RGB][nvjpeg] "
                  << "decode=" << us(t0, t1) << "us"
                  << "  buf_copy=" << us(t1, t2) << "us"
                  << "  total=" << us(t_total_start, t2) << "us"
                  << "  bytes=" << bytes_used << std::endl;
#endif
        break;
      }
#endif

      // ── Path 2: libjpeg-turbo — direct MJPEG→RGB (CPU) ─────────
      case DecodeEngine::TURBO_JPEG:
      {
#ifdef UVC_DECODE_DEBUG
        auto t0 = std::chrono::steady_clock::now();
#endif
        struct jpeg_decompress_struct cinfo;
        struct turbo_jerr jerr;
        cinfo.err = jpeg_std_error(&jerr.pub);
        jerr.pub.error_exit = turbo_err;

        if (setjmp(jerr.jb)) {
          std::cerr << "[MJPEG2RGB] libjpeg-turbo decode error" << std::endl;
          jpeg_destroy_decompress(&cinfo);
          if (++m_decode_fail_count > 3) { fallback_decode_engine(); }
          return;
        }

        jpeg_create_decompress(&cinfo);
        jpeg_mem_src(&cinfo, reinterpret_cast<const unsigned char *>(src), bytes_used);
        jpeg_read_header(&cinfo, TRUE);
        cinfo.out_color_space = JCS_RGB;
        jpeg_start_decompress(&cinfo);

        int row_stride = cinfo.output_width * cinfo.output_components;
        while (cinfo.output_scanline < cinfo.output_height) {
          JSAMPROW row = reinterpret_cast<JSAMPROW>(dest) +
            cinfo.output_scanline * row_stride;
          jpeg_read_scanlines(&cinfo, &row, 1);
        }
        jpeg_finish_decompress(&cinfo);
        jpeg_destroy_decompress(&cinfo);
        m_decode_fail_count = 0;
#ifdef UVC_DECODE_DEBUG
        auto t1 = std::chrono::steady_clock::now();
        auto us = [](auto a, auto b) {
          return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
        };
        std::cerr << "[DEBUG][MJPEG2RGB][turbo] "
                  << "total=" << us(t0, t1) << "us"
                  << "  bytes=" << bytes_used << std::endl;
#endif
        break;
      }

      // ── Path 3: mjpeg_cuvid (GPU decode) ───────────────────────
      case DecodeEngine::MJPEG_CUVID:
      {
#ifdef UVC_DECODE_DEBUG
        auto t0 = std::chrono::steady_clock::now();
#endif
        // [Step 1] Prepare AVPacket from MJPEG buffer
#ifdef HAS_NPP
        if (m_use_npp) {
          if (!m_is_tegra) {
            // dGPU: Pinned input buffer for PCIe DMA acceleration
            if (static_cast<size_t>(bytes_used) > m_max_mjpeg_buf_size) {
              m_max_mjpeg_buf_size = static_cast<size_t>(bytes_used) * 2;
              cudaFreeHost(m_pinned_in_buf);
              cudaHostAlloc(&m_pinned_in_buf, m_max_mjpeg_buf_size, cudaHostAllocDefault);
            }
          } else {
            // Tegra: Regular buffer, unified memory (no PCIe DMA benefit)
            if (static_cast<size_t>(bytes_used) > m_max_mjpeg_buf_size) {
              m_max_mjpeg_buf_size = static_cast<size_t>(bytes_used) * 2;
              m_pinned_in_buf = realloc(m_pinned_in_buf, m_max_mjpeg_buf_size);
            }
          }
          memcpy(m_pinned_in_buf, src, bytes_used);
          AVPacket avpacket{};
          avpacket.data = reinterpret_cast<uint8_t *>(m_pinned_in_buf);
          avpacket.size = bytes_used;
          m_result = avcodec_send_packet(m_avcodec_context, &avpacket);
          av_packet_unref(&avpacket);
        } else
#endif
        {
          AVPacket avpacket{};
          av_packet_from_data(&avpacket, reinterpret_cast<uint8_t *>(av_malloc(bytes_used)),
            bytes_used);
          memcpy(avpacket.data, src, bytes_used);
          m_result = avcodec_send_packet(m_avcodec_context, &avpacket);
          av_packet_unref(&avpacket);
        }

        if (m_result != 0) {
          std::cerr << "Failed to send AVPacket to decode: ";
          print_av_error_string(m_result);
          return;
        }
#ifdef UVC_DECODE_DEBUG
        auto t1 = std::chrono::steady_clock::now();
#endif

        // [Step 2] MJPEG decode
        m_result = avcodec_receive_frame(m_avcodec_context, m_avframe_device);
        if (m_result == AVERROR(EAGAIN) || m_result == AVERROR_EOF) {
          return;
        } else if (m_result < 0) {
          std::cerr << "Failed to recieve decoded frame from codec: ";
          print_av_error_string(m_result);
          if (++m_decode_fail_count > 3) { fallback_decode_engine(); }
          return;
        }
#ifdef UVC_DECODE_DEBUG
        auto t2 = std::chrono::steady_clock::now();
#endif

        // [Step 3] YUV -> RGB conversion
#ifdef HAS_NPP
        if (m_use_npp) {
          // NPP GPU pipeline: NV12 (CUDA) -> RGB (GPU)
          const Npp8u * pSrc[2] = {
            m_avframe_device->data[0],   // Y plane
            m_avframe_device->data[1],   // UV interleaved plane
          };
          NppiSize oSizeROI = {m_avframe_device->width, m_avframe_device->height};
          NppStatus npp_st = nppiNV12ToRGB_8u_P2C3R_Ctx(
            pSrc, m_avframe_device->linesize[0],
            m_gpu_rgb_buf, m_avframe_device->width * 3,
            oSizeROI, m_npp_stream_ctx);
          if (npp_st != NPP_SUCCESS) {
            std::cerr << "[MJPEG2RGB] NPP NV12->RGB failed, status=" << npp_st << std::endl;
            return;
          }

          // [Step 4] GPU RGB -> dest
          if (!m_is_tegra) {
            // dGPU: GPU VRAM -> pinned host buffer (PCIe DMA) -> dest
            cudaMemcpyAsync(m_pinned_out_buf, m_gpu_rgb_buf, m_gpu_rgb_size,
              cudaMemcpyDeviceToHost, m_npp_stream_ctx.hStream);
            cudaStreamSynchronize(m_npp_stream_ctx.hStream);
            memcpy(dest, m_pinned_out_buf, m_gpu_rgb_size);
          } else {
            // Tegra: Unified memory - CPU can directly read GPU buffer.
            // No D2H copy needed, just sync and memcpy.
            cudaStreamSynchronize(m_npp_stream_ctx.hStream);
            memcpy(dest, m_gpu_rgb_buf, m_gpu_rgb_size);
          }
        } else
#endif
        {
          // sws_scale pipeline: hw frame -> CPU -> sws_scale -> RGB
          AVFrame * sws_src_frame = m_avframe_device;
          if (!m_avframe_cpu) {
            m_avframe_cpu = av_frame_alloc();
          }
          m_result = av_hwframe_transfer_data(m_avframe_cpu, m_avframe_device, 0);
          if (m_result < 0) {
            std::cerr << "Failed to transfer hw frame to CPU: ";
            print_av_error_string(m_result);
            return;
          }
          sws_src_frame = m_avframe_cpu;

          // Create sws_context lazily with actual CPU format from hw transfer
          if (!m_sws_context) {
            m_sws_context = sws_getContext(
              sws_src_frame->width, sws_src_frame->height,
              (AVPixelFormat)sws_src_frame->format,
              m_avframe_rgb->width, m_avframe_rgb->height,
              (AVPixelFormat)m_avframe_rgb->format, SWS_FAST_BILINEAR,
              NULL, NULL, NULL);
          }

          // YUV -> RGB24 color space conversion (CPU)
          sws_scale(
            m_sws_context, sws_src_frame->data,
            sws_src_frame->linesize, 0, sws_src_frame->height,
            m_avframe_rgb->data, m_avframe_rgb->linesize);

          av_image_copy_to_buffer(
            const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(dest)),
            m_avframe_rgb_size, m_avframe_rgb->data,
            m_avframe_rgb->linesize, (AVPixelFormat)m_avframe_rgb->format,
            m_avframe_rgb->width, m_avframe_rgb->height, m_align);
        }
#ifdef UVC_DECODE_DEBUG
        auto t3 = std::chrono::steady_clock::now();
        auto us = [](auto a, auto b) {
          return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
        };
        std::cerr << "[DEBUG][MJPEG2RGB][cuvid] "
                  << "pkt_copy=" << us(t0, t1) << "us"
                  << "  decode=" << us(t1, t2) << "us"
                  << "  yuv2rgb=" << us(t2, t3) << "us"
                  << "  total=" << us(t_total_start, t3) << "us"
                  << "  bytes=" << bytes_used << std::endl;
#endif
        break;
      }

      // ── Path 4: ffmpeg software decoder + sws_scale (CPU) ──────
      case DecodeEngine::FFMPEG_SW:
      {
#ifdef UVC_DECODE_DEBUG
        auto t0 = std::chrono::steady_clock::now();
#endif
        AVPacket avpacket{};
        av_packet_from_data(&avpacket, reinterpret_cast<uint8_t *>(av_malloc(bytes_used)),
          bytes_used);
        memcpy(avpacket.data, src, bytes_used);
#ifdef UVC_DECODE_DEBUG
        auto t1 = std::chrono::steady_clock::now();
#endif

        m_result = avcodec_send_packet(m_avcodec_context, &avpacket);
        av_packet_unref(&avpacket);

        if (m_result != 0) {
          std::cerr << "Failed to send AVPacket to decode: ";
          print_av_error_string(m_result);
          return;
        }
#ifdef UVC_DECODE_DEBUG
        auto t2 = std::chrono::steady_clock::now();
#endif

        m_result = avcodec_receive_frame(m_avcodec_context, m_avframe_device);
        if (m_result == AVERROR(EAGAIN) || m_result == AVERROR_EOF) {
          return;
        } else if (m_result < 0) {
          std::cerr << "Failed to recieve decoded frame from codec: ";
          print_av_error_string(m_result);
          if (++m_decode_fail_count > 3) { fallback_decode_engine(); }
          return;
        }
        m_decode_fail_count = 0;
#ifdef UVC_DECODE_DEBUG
        auto t3 = std::chrono::steady_clock::now();
#endif

        // sws_scale: YUV -> RGB24 color space conversion (CPU)
        sws_scale(
          m_sws_context, m_avframe_device->data,
          m_avframe_device->linesize, 0, m_avframe_device->height,
          m_avframe_rgb->data, m_avframe_rgb->linesize);

        av_image_copy_to_buffer(
          const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(dest)),
          m_avframe_rgb_size, m_avframe_rgb->data,
          m_avframe_rgb->linesize, (AVPixelFormat)m_avframe_rgb->format,
          m_avframe_rgb->width, m_avframe_rgb->height, m_align);
#ifdef UVC_DECODE_DEBUG
        auto t4 = std::chrono::steady_clock::now();
        auto us = [](auto a, auto b) {
          return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
        };
        std::cerr << "[DEBUG][MJPEG2RGB][ffmpeg_sw] "
                  << "pkt_copy=" << us(t0, t1) << "us"
                  << "  decode=" << us(t1, t2) + us(t2, t3) << "us"
                  << "  yuv2rgb=" << us(t3, t4) << "us"
                  << "  total=" << us(t_total_start, t4) << "us"
                  << "  bytes=" << bytes_used << std::endl;
#endif
        break;
      }
    }  // switch
  }

private:
  // ── Decode engine selection ─────────────────────────────────────────
  enum class DecodeEngine { NVJPEG, MJPEG_CUVID, TURBO_JPEG, FFMPEG_SW };

  // ── Runtime engine init / cleanup / fallback ──────────────────────
  void init_engine(DecodeEngine engine, const format_arguments_t & args)
  {
    switch (engine) {
      case DecodeEngine::NVJPEG:
#ifdef HAS_NVJPEG
        init_nvjpeg();
#else
        throw std::runtime_error("[MJPEG2RGB] nvjpeg not compiled");
#endif
        break;
      case DecodeEngine::MJPEG_CUVID:
        init_mjpeg_cuvid(args);
        break;
      case DecodeEngine::TURBO_JPEG:
        m_gpu_rgb_size = static_cast<size_t>(args.width * args.height * 3);
        break;
      case DecodeEngine::FFMPEG_SW:
        init_ffmpeg_sw(args);
        break;
    }
  }

  void cleanup_current_engine()
  {
    switch (m_decode_engine) {
      case DecodeEngine::NVJPEG:
#ifdef HAS_NVJPEG
        cleanup_nvjpeg();
#endif
        break;
      case DecodeEngine::MJPEG_CUVID:
        if (m_avcodec_context) { avcodec_free_context(&m_avcodec_context); m_avcodec_context = nullptr; }
        if (m_avparser) { av_parser_close(m_avparser); m_avparser = nullptr; }
        if (m_hw_device_ctx) { av_buffer_unref(&m_hw_device_ctx); m_hw_device_ctx = nullptr; }
        if (m_sws_context) { sws_freeContext(m_sws_context); m_sws_context = nullptr; }
#ifdef HAS_NPP
        if (m_gpu_rgb_buf) { cudaFree(m_gpu_rgb_buf); m_gpu_rgb_buf = nullptr; }
        if (!m_is_tegra) {
          if (m_pinned_in_buf) { cudaFreeHost(m_pinned_in_buf); m_pinned_in_buf = nullptr; }
          if (m_pinned_out_buf) { cudaFreeHost(m_pinned_out_buf); m_pinned_out_buf = nullptr; }
        } else {
          if (m_pinned_in_buf) { free(m_pinned_in_buf); m_pinned_in_buf = nullptr; }
        }
        if (m_npp_stream_ctx.hStream) { cudaStreamDestroy(m_npp_stream_ctx.hStream); m_npp_stream_ctx = {}; }
#endif
        m_use_npp = false;
        m_is_hw_dec = false;
        break;
      case DecodeEngine::TURBO_JPEG:
        break;  // stateless, nothing to clean
      case DecodeEngine::FFMPEG_SW:
        if (m_avcodec_context) { avcodec_free_context(&m_avcodec_context); m_avcodec_context = nullptr; }
        if (m_avparser) { av_parser_close(m_avparser); m_avparser = nullptr; }
        if (m_sws_context) { sws_freeContext(m_sws_context); m_sws_context = nullptr; }
        m_is_hw_dec = false;
        break;
    }
  }

  void ensure_avframe_rgb(const format_arguments_t & args)
  {
    if (m_decode_engine == DecodeEngine::TURBO_JPEG ||
        m_decode_engine == DecodeEngine::NVJPEG) return;
    m_avframe_rgb->width = args.width;
    m_avframe_rgb->height = args.height;
    m_avframe_rgb->format = AV_PIX_FMT_RGB24;
    m_result = av_frame_get_buffer(m_avframe_rgb, m_align);
    if (m_result != 0) print_av_error_string(m_result);
    m_avframe_rgb_size = static_cast<size_t>(
      av_image_get_buffer_size((AVPixelFormat)m_avframe_rgb->format,
        m_avframe_rgb->width, m_avframe_rgb->height, m_align));
  }

  // Runtime fallback: switch to next engine in chain on consecutive decode failures
  void fallback_decode_engine()
  {
    DecodeEngine old_engine = m_decode_engine;
    cleanup_current_engine();

    if (old_engine == DecodeEngine::NVJPEG || old_engine == DecodeEngine::MJPEG_CUVID) {
      // native/ffmpeg_hw → turbo
      std::cerr << "[MJPEG2RGB] Runtime fallback: HW → turbo JPEG" << std::endl;
      m_decode_engine = DecodeEngine::TURBO_JPEG;
      m_gpu_rgb_size = static_cast<size_t>(m_width * m_height * 3);
    } else if (old_engine == DecodeEngine::TURBO_JPEG) {
      // turbo → ffmpeg sw
      std::cerr << "[MJPEG2RGB] Runtime fallback: turbo → ffmpeg sw" << std::endl;
      m_decode_engine = DecodeEngine::FFMPEG_SW;
      try {
        init_ffmpeg_sw(m_format_args);
        ensure_avframe_rgb(m_format_args);
      } catch (const std::exception & e) {
        throw std::runtime_error(
          std::string("[MJPEG2RGB] All decoders failed, last error: ") + e.what());
      }
      return;
    } else {
      // ffmpeg_sw is the last resort — should not reach here
      throw std::runtime_error("[MJPEG2RGB] ffmpeg sw decoder failed, no more fallback");
    }
    m_decode_fail_count = 0;
  }

  // Check if nvjpeg is safe to use on the current GPU.
  // nvjpeg 13.0.x has a CUDA state corruption bug on Blackwell (CC >= 12.0):
  //   - multi-frame decode progressively fails with ALLOCATOR_FAILURE / EXECUTION_FAILED
  //   - handle destroy permanently corrupts CUDA state
  //   - multiple handles accelerate the corruption
  // This bug is expected to be fixed in a future CUDA toolkit release.
#ifdef HAS_NVJPEG
  static bool isNvjpegSafe()
  {
    static int cached_cc_major = -1;
    if (cached_cc_major >= 0) return cached_cc_major < 12;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
      cached_cc_major = prop.major;
      std::cerr << "[MJPEG2RGB] GPU: " << prop.name << " CC " << prop.major << "." << prop.minor << std::endl;
      return prop.major < 12;
    }
    cached_cc_major = 0;  // assume safe if can't query
    return true;
  }
#endif

  // Runtime detection of NVIDIA platform (dGPU RTX or Tegra SoC)
  static bool isNvidiaPlatform()
  {
    if (isTegraPlatform()) return true;
    // Check for NVIDIA dGPU via nvidia-smi
    static int cached = -1;
    if (cached >= 0) return cached;
    FILE * fp = popen("nvidia-smi >/dev/null 2>&1; echo $?", "r");
    if (fp) {
      int rc = 0;
      if (fscanf(fp, "%d", &rc) == 1) cached = (rc == 0) ? 1 : 0;
      else cached = 0;
      pclose(fp);
    } else {
      cached = 0;
    }
    return cached;
  }

  // Runtime detection of NVIDIA Tegra (SoC) platforms (Orin, Thor, etc.)
  // Tegra SoCs have unified memory architecture (CPU and GPU share the same physical RAM),
  // so pinned memory and explicit D2H copies are unnecessary and add overhead.
  static bool isTegraPlatform()
  {
#if defined(__aarch64__) || defined(__arm64__)
    // Check /proc/device-tree/compatible for "nvidia" (most reliable on JetPack)
    std::ifstream compatible("/proc/device-tree/compatible");
    if (compatible.is_open()) {
      std::string content((std::istreambuf_iterator<char>(compatible)),
                           std::istreambuf_iterator<char>());
      if (content.find("nvidia") != std::string::npos) {
        std::cerr << "[MJPEG2RGB] Tegra SoC detected via /proc/device-tree/compatible (unified memory mode)" << std::endl;
        return true;
      }
    }
    // Fallback: check /etc/nv_tegra_release (present on older JetPack)
    std::ifstream tegra_release("/etc/nv_tegra_release");
    if (tegra_release.is_open()) {
      std::cerr << "[MJPEG2RGB] Tegra SoC detected via /etc/nv_tegra_release (unified memory mode)" << std::endl;
      return true;
    }
#endif
    return false;
  }

  // Find the platform-appropriate ffmpeg HW MJPEG decoder
  static const AVCodec * find_hw_mjpeg_decoder()
  {
    // NVIDIA (RTX dGPU or Tegra SoC): mjpeg_cuvid
    const AVCodec * codec = avcodec_find_decoder_by_name("mjpeg_cuvid");
    if (codec) {
      std::cerr << "[MJPEG2RGB] Using HW decoder: mjpeg_cuvid" << std::endl;
      return codec;
    }
    // TODO: other SoC ffmpeg HW MJPEG decoder
    // e.g., avcodec_find_decoder_by_name("mjpeg_rkmpp") for Rockchip
    // e.g., avcodec_find_decoder_by_name("mjpeg_v4l2m2m") for V4L2 mem2mem
    return nullptr;
  }

  // ── nvjpeg init / cleanup / helpers ────────────────────────────────
#ifdef HAS_NVJPEG

  // Log CUDA memory info for diagnostics (no-op if CUDA query fails)
  static void log_cuda_mem_info(const char * stage)
  {
    size_t free_b = 0, total_b = 0;
    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err == cudaSuccess) {
      std::cerr << "[MJPEG2RGB][CUDA] " << stage
                << ": free=" << (free_b >> 20) << " MB"
                << ", total=" << (total_b >> 20) << " MB" << std::endl;
    }
  }

  // Recreate nvjpeg handle with HYBRID backend (runtime recovery from ALLOCATOR_FAILURE).
  // Root cause: nvjpeg DEFAULT backend's internal workspace allocator may fail on
  // Tegra SoC unified memory (e.g., Thor). HYBRID backend uses NVIDIA's HW JPEG
  // decoder + CUDA color conversion, which uses a different allocation path.
  bool recreate_nvjpeg_hybrid()
  {
    cleanup_nvjpeg();
    nvjpegStatus_t status = nvjpegCreate(NVJPEG_BACKEND_HYBRID, nullptr, &m_nvjpeg_handle);
    if (status != NVJPEG_STATUS_SUCCESS) {
      std::cerr << "[MJPEG2RGB] nvjpegCreate(HYBRID) failed: "
                << status << " (" << nvjpeg_status_str(status) << ")" << std::endl;
      return false;
    }
    status = nvjpegJpegStateCreate(m_nvjpeg_handle, &m_nvjpeg_state);
    if (status != NVJPEG_STATUS_SUCCESS) {
      std::cerr << "[MJPEG2RGB] nvjpegJpegStateCreate(HYBRID) failed: "
                << status << " (" << nvjpeg_status_str(status) << ")" << std::endl;
      cleanup_nvjpeg();
      return false;
    }
    // Re-allocate GPU RGB buffer
    cudaError_t cerr = cudaMalloc(&m_nvjpeg_rgb_buf, m_gpu_rgb_size);
    if (cerr != cudaSuccess) {
      std::cerr << "[MJPEG2RGB] cudaMalloc for HYBRID RGB buffer failed: "
                << cudaGetErrorString(cerr) << std::endl;
      cleanup_nvjpeg();
      return false;
    }
    m_nvjpeg_buf_size = static_cast<size_t>(m_width * m_height);
    m_nvjpeg_buf = malloc(m_nvjpeg_buf_size);
    m_nvjpeg_active_backend = "HYBRID";
    log_cuda_mem_info("after HYBRID recovery");
    std::cerr << "[MJPEG2RGB] nvjpeg recreated with HYBRID backend (runtime recovery)" << std::endl;
    return true;
  }

  void init_nvjpeg()
  {
    // Guard: nvjpeg is unsafe on Blackwell (CC >= 12.0)
    if (!isNvjpegSafe()) {
      throw std::runtime_error(
        "[MJPEG2RGB] nvjpeg disabled on Blackwell (CC >= 12.0) due to CUDA state corruption bug");
    }

    log_cuda_mem_info("before nvjpegCreate");

    // Try DEFAULT backend first; on Tegra SoC, fall back to HYBRID if DEFAULT fails.
    // Root cause: nvjpeg DEFAULT backend uses CUDA memory allocation patterns
    // incompatible with some Tegra SoC unified memory architectures (e.g., Thor),
    // causing NVJPEG_STATUS_ALLOCATOR_FAILURE during nvjpegDecode.
    // HYBRID backend (HW JPEG decoder + CUDA color conversion) uses a different
    // allocation path that works correctly on these platforms.
    nvjpegBackend_t backends[] = {NVJPEG_BACKEND_DEFAULT, NVJPEG_BACKEND_HYBRID};
    const char * backend_names[] = {"DEFAULT", "HYBRID"};
    int num_backends = m_is_tegra ? 2 : 1;  // only Tegra tries HYBRID fallback

    nvjpegStatus_t status = NVJPEG_STATUS_INTERNAL_ERROR;
    for (int i = 0; i < num_backends; i++) {
      std::cerr << "[MJPEG2RGB] Trying nvjpeg backend: " << backend_names[i] << std::endl;
      status = nvjpegCreate(backends[i], nullptr, &m_nvjpeg_handle);
      if (status == NVJPEG_STATUS_SUCCESS) {
        m_nvjpeg_active_backend = backend_names[i];
        break;
      }
      std::cerr << "[MJPEG2RGB] nvjpegCreate(" << backend_names[i] << ") failed: "
                << status << " (" << nvjpeg_status_str(status) << ")" << std::endl;
    }
    if (status != NVJPEG_STATUS_SUCCESS) {
      throw std::runtime_error(
              std::string("[MJPEG2RGB] nvjpegCreate failed for all backends: ") +
              std::to_string(status) + " (" + nvjpeg_status_str(status) + ")");
    }
    status = nvjpegJpegStateCreate(m_nvjpeg_handle, &m_nvjpeg_state);
    if (status != NVJPEG_STATUS_SUCCESS) {
      throw std::runtime_error(
              std::string("[MJPEG2RGB] nvjpegJpegStateCreate failed: ") +
              std::to_string(status) + " (" + nvjpeg_status_str(status) + ")");
    }

    m_gpu_rgb_size = static_cast<size_t>(m_width * m_height * 3);
    cudaError_t cerr = cudaMalloc(&m_nvjpeg_rgb_buf, m_gpu_rgb_size);
    if (cerr != cudaSuccess) {
      throw std::runtime_error(
              std::string("[MJPEG2RGB] cudaMalloc for nvjpeg RGB buffer failed: ") +
              cudaGetErrorString(cerr));
    }

    m_nvjpeg_buf_size = static_cast<size_t>(m_width * m_height);  // initial, grows dynamically
    m_nvjpeg_buf = malloc(m_nvjpeg_buf_size);

    log_cuda_mem_info("after nvjpeg init");
    std::cerr << "[MJPEG2RGB] nvjpeg decoder initialized (backend=" << m_nvjpeg_active_backend
              << ", direct MJPEG→RGB)" << std::endl;
  }

  void cleanup_nvjpeg()
  {
    if (m_nvjpeg_state) {nvjpegJpegStateDestroy(m_nvjpeg_state); m_nvjpeg_state = nullptr;}
    if (m_nvjpeg_handle) {nvjpegDestroy(m_nvjpeg_handle); m_nvjpeg_handle = nullptr;}
    if (m_nvjpeg_rgb_buf) {cudaFree(m_nvjpeg_rgb_buf); m_nvjpeg_rgb_buf = nullptr;}
    if (m_nvjpeg_buf) {free(m_nvjpeg_buf); m_nvjpeg_buf = nullptr;}
  }
#endif

  // ── mjpeg_cuvid init (existing HW decode path) ────────────────────
  void init_mjpeg_cuvid(const format_arguments_t & args)
  {
    m_avcodec = find_hw_mjpeg_decoder();
    if (!m_avcodec) {
      throw std::runtime_error("Could not find HW MJPEG decoder (mjpeg_cuvid)");
    }
    m_avparser = av_parser_init(AVCodecID::AV_CODEC_ID_MJPEG);
    if (!m_avparser) {
      throw std::runtime_error("Could not find MJPEG parser");
    }

    m_avcodec_context = avcodec_alloc_context3(m_avcodec);

    // Suppress warnings from ffmpeg libraries to avoid spamming the console
    av_log_set_level(AV_LOG_FATAL);
    av_log_set_flags(AV_LOG_SKIP_REPEATED);
    // av_log_set_flags(AV_LOG_PRINT_LEVEL);

    m_avcodec_context->width = args.width;
    m_avcodec_context->height = args.height;
    m_avcodec_context->codec_type = AVMEDIA_TYPE_VIDEO;

    m_is_hw_dec = true;

    // Hardware decode: mjpeg_cuvid -> CUDA frames
    if (av_hwdevice_ctx_create(&m_hw_device_ctx, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0) < 0) {
      throw std::runtime_error("Failed to create CUDA hardware device context");
    }
    m_avcodec_context->hw_device_ctx = av_buffer_ref(m_hw_device_ctx);
    m_avcodec_context->pix_fmt = AV_PIX_FMT_CUDA;

    m_avframe_device->width = args.width;
    m_avframe_device->height = args.height;
    m_avframe_device->format = AV_PIX_FMT_CUDA;

#ifdef HAS_NPP
    // NPP GPU pipeline (dGPU/GPGPU): mjpeg_cuvid -> NPP NV12->RGB -> pinned memcpy D2H
    // NPP GPU pipeline (Tegra SoC):  mjpeg_cuvid -> NPP NV12->RGB -> direct CPU read (unified memory, zero-copy)
    m_use_npp = true;
    m_gpu_rgb_size = static_cast<size_t>(args.width * args.height * 3);
    cudaError_t cerr = cudaMalloc(&m_gpu_rgb_buf, m_gpu_rgb_size);
    if (cerr != cudaSuccess) {
      std::cerr << "[MJPEG2RGB] cudaMalloc failed: " << cudaGetErrorString(cerr)
                << ", falling back to sws_scale" << std::endl;
      m_use_npp = false;
    } else {
      if (!m_is_tegra) {
        // dGPU (RTX): Pinned (page-locked) host buffers for PCIe DMA acceleration
        m_max_mjpeg_buf_size = static_cast<size_t>(args.width) * args.height;
        cudaHostAlloc(&m_pinned_in_buf, m_max_mjpeg_buf_size, cudaHostAllocDefault);
        cudaHostAlloc(&m_pinned_out_buf, m_gpu_rgb_size, cudaHostAllocDefault);
        m_npp_stream_ctx = _init_npp_stream_context();
        std::cerr << "[MJPEG2RGB] NPP GPU pipeline enabled (pinned memory, dGPU): "
                  << "mjpeg_cuvid -> NPP -> pinned D2H" << std::endl;
      } else {
        // Tegra SoC (Orin/Thor): Unified memory, no pinned buffers needed.
        // CPU can directly read GPU-allocated memory (cudaMalloc output).
        // Regular malloc for MJPEG input buffer (no PCIe DMA benefit).
        m_max_mjpeg_buf_size = static_cast<size_t>(args.width) * args.height;
        m_pinned_in_buf = malloc(m_max_mjpeg_buf_size);
        m_npp_stream_ctx = _init_npp_stream_context();
        std::cerr << "[MJPEG2RGB] NPP GPU pipeline enabled (unified memory, Tegra SoC): "
                  << "mjpeg_cuvid -> NPP -> direct CPU read" << std::endl;
      }
    }
#endif

    if (!m_use_npp) {
      // Fallback: av_hwframe_transfer_data -> sws_scale (CPU)
      m_avframe_cpu = nullptr;
      m_sws_context = nullptr;
    }

    m_avframe_device_size = static_cast<size_t>(
      av_image_get_buffer_size(
        AV_PIX_FMT_NV12,
        m_avframe_device->width,
        m_avframe_device->height,
        m_align));

    // Initialize AVCodecContext
    if (avcodec_open2(m_avcodec_context, m_avcodec, &m_avoptions) < 0) {
      throw std::runtime_error("Could not open decoder");
    }
  }

  // ── ffmpeg software decoder init ────────────────────────────────────
  void init_ffmpeg_sw(const format_arguments_t & args)
  {
    m_avcodec = avcodec_find_decoder(AV_CODEC_ID_MJPEG);
    if (!m_avcodec) {
      throw std::runtime_error("Could not find ffmpeg MJPEG software decoder");
    }
    m_avparser = av_parser_init(AVCodecID::AV_CODEC_ID_MJPEG);

    m_avcodec_context = avcodec_alloc_context3(m_avcodec);

    // Suppress warnings from ffmpeg libraries to avoid spamming the console
    av_log_set_level(AV_LOG_FATAL);
    av_log_set_flags(AV_LOG_SKIP_REPEATED);

    m_avcodec_context->width = args.width;
    m_avcodec_context->height = args.height;
    m_avcodec_context->codec_type = AVMEDIA_TYPE_VIDEO;

    m_is_hw_dec = false;

    // Software decode pipeline: mjpeg -> YUV422P CPU frames -> sws_scale -> RGB
    m_avframe_device->width = args.width;
    m_avframe_device->height = args.height;
    m_avframe_device->format = formats::get_av_pixel_format_from_string(args.av_device_format_str);
    m_avcodec_context->pix_fmt = (AVPixelFormat)m_avframe_device->format;

    m_sws_context = sws_getContext(
      args.width, args.height, (AVPixelFormat)m_avframe_device->format,
      args.width, args.height, (AVPixelFormat)AV_PIX_FMT_RGB24, SWS_FAST_BILINEAR,
      NULL, NULL, NULL);

    m_avframe_device_size = static_cast<size_t>(
      av_image_get_buffer_size(
        (AVPixelFormat)m_avframe_device->format,
        m_avframe_device->width,
        m_avframe_device->height,
        m_align));

    // Initialize AVCodecContext
    if (avcodec_open2(m_avcodec_context, m_avcodec, &m_avoptions) < 0) {
      throw std::runtime_error("Could not open decoder");
    }

    // Software decode: pre-allocate CPU frame buffers
    m_result = av_frame_get_buffer(m_avframe_device, m_align);
    if (m_result != 0) {
      print_av_error_string(m_result);
    }

    std::cerr << "[MJPEG2RGB] ffmpeg software decoder initialized: "
              << m_avcodec->name << " + sws_scale" << std::endl;
  }

  void print_av_error_string(int & err_code)
  {
    av_make_error_string(m_averror_str, AV_ERROR_MAX_STRING_SIZE, err_code);
    std::cerr << m_averror_str << std::endl;
  }

  // ── libjpeg-turbo error handling ────────────────────────────────────
  struct turbo_jerr {
    struct jpeg_error_mgr pub;
    jmp_buf jb;
  };
  static void turbo_err(j_common_ptr c)
  {
    longjmp(reinterpret_cast<turbo_jerr *>(c->err)->jb, 1);
  }

  // ── Member variables ────────────────────────────────────────────────
  format_arguments_t m_format_args;
  DecodeEngine m_decode_engine = DecodeEngine::FFMPEG_SW;
  std::string m_decoder_mode = "native_hw";
  int m_decode_fail_count = 0;
  int m_width = 0;
  int m_height = 0;

  const AVCodec * m_avcodec;
  AVCodecContext * m_avcodec_context;
  AVCodecParserContext * m_avparser;
  AVFrame * m_avframe_device;
  AVFrame * m_avframe_cpu;     // CPU frame for hw->sw transfer (nullptr for software decode)
  AVFrame * m_avframe_rgb;
  AVDictionary * m_avoptions;
  AVBufferRef * m_hw_device_ctx;  // CUDA hardware device context
  SwsContext * m_sws_context;
  size_t m_avframe_device_size;
  size_t m_avframe_rgb_size;
  char * m_averror_str;
  int m_result = 0;
  bool m_is_hw_dec = false;
  bool m_use_npp = false;
  bool m_is_tegra = false;  // Tegra SoC: unified memory, no pinned/D2H needed
  size_t m_gpu_rgb_size = 0;

#ifdef HAS_NPP
  Npp8u * m_gpu_rgb_buf = nullptr;  // GPU buffer for NPP RGB output
  void * m_pinned_in_buf = nullptr;   // Pinned host buffer for MJPEG input (dGPU: faster H2D DMA)
  void * m_pinned_out_buf = nullptr;  // Pinned host buffer for RGB output (dGPU: faster D2H DMA)
  size_t m_max_mjpeg_buf_size = 0;
  NppStreamContext m_npp_stream_ctx{};

  // 初始化 NppStreamContext（需要从 CUDA device properties 填充）
  static NppStreamContext _init_npp_stream_context()
  {
    NppStreamContext ctx{};
    cudaStreamCreate(&ctx.hStream);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    ctx.nCudaDeviceId = 0;
    ctx.nMultiProcessorCount = prop.multiProcessorCount;
    ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
    ctx.nSharedMemPerBlock = prop.sharedMemPerBlock;
    ctx.nCudaDevAttrComputeCapabilityMajor = prop.major;
    ctx.nCudaDevAttrComputeCapabilityMinor = prop.minor;
    ctx.nStreamFlags = 0;
    return ctx;
  }
#endif

#ifdef HAS_NVJPEG
  nvjpegHandle_t m_nvjpeg_handle = nullptr;
  nvjpegJpegState_t m_nvjpeg_state = nullptr;
  unsigned char * m_nvjpeg_rgb_buf = nullptr;  // GPU buffer for nvjpeg RGB output
  void * m_nvjpeg_buf = nullptr;               // Host buffer for MJPEG input
  size_t m_nvjpeg_buf_size = 0;
  std::string m_nvjpeg_active_backend = "DEFAULT";  // "DEFAULT" or "HYBRID"
  bool m_nvjpeg_hybrid_tried = false;               // guard: only try HYBRID recovery once
#endif

  const int m_align = 32;
};

}  // namespace formats
}  // namespace linker_decxin_camera

#endif  // USB_CAM__FORMATS__MJPEG_HPP_
