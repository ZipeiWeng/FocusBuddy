/*
 *  Copyright (c) 2012 The WebRTC project authors. All Rights Reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS.  All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */

/* Loopy portability: generic-C dispatch is fixed at link time. This build
 * deliberately does not select ARM/NEON/MIPS implementations. Consequently
 * initialisation requires no mutable globals, pthreads, heap or RTOS locks. */
#include "include/signal_processing_library.h"
MaxAbsValueW16 WebRtcSpl_MaxAbsValueW16 = WebRtcSpl_MaxAbsValueW16C;
MaxAbsValueW32 WebRtcSpl_MaxAbsValueW32 = WebRtcSpl_MaxAbsValueW32C;
MaxValueW16 WebRtcSpl_MaxValueW16 = WebRtcSpl_MaxValueW16C;
MaxValueW32 WebRtcSpl_MaxValueW32 = WebRtcSpl_MaxValueW32C;
MinValueW16 WebRtcSpl_MinValueW16 = WebRtcSpl_MinValueW16C;
MinValueW32 WebRtcSpl_MinValueW32 = WebRtcSpl_MinValueW32C;
CrossCorrelation WebRtcSpl_CrossCorrelation = WebRtcSpl_CrossCorrelationC;
DownsampleFast WebRtcSpl_DownsampleFast = WebRtcSpl_DownsampleFastC;
ScaleAndAddVectorsWithRound WebRtcSpl_ScaleAndAddVectorsWithRound = WebRtcSpl_ScaleAndAddVectorsWithRoundC;
void WebRtcSpl_Init(void) {}
