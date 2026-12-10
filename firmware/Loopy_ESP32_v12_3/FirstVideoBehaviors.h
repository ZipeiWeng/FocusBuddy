#pragma once
#include "CommonBehaviorTypes.h"

// FIRST uploaded video, 30 FPS. Source-fitted geometry, not original renderer code.
// Entries intentionally reuse overlapping pieces of one continuous close-up.
// Keep all five channels together; no mirroring, new directions or speed scaling.
// Blink-occluded pupil geometry is marked/interpolated in the accompanying CSV.
namespace FocusBuddyEyes {
static constexpr ReferenceSample FIRST_LEFT_DOWN_ARC_SAMPLES[] = {
  {-0.029420f, -0.079371f, 0.708453f, 0.728826f, 0.000000f}, // f676; observed_unsmoothed
  {-0.006677f, -0.068948f, 0.695950f, 0.706862f, 0.000000f}, // f677; observed_unsmoothed
  {-0.007814f, -0.065610f, 0.703302f, 0.703460f, 0.000000f}, // f678; observed_unsmoothed
  {-0.009562f, -0.069395f, 0.694466f, 0.701828f, 0.000000f}, // f679; observed_unsmoothed
  {-0.015195f, -0.066664f, 0.692430f, 0.701069f, 0.000000f}, // f680; observed_unsmoothed
  {-0.000727f, -0.089116f, 0.687241f, 0.698300f, 0.000000f}, // f681; observed_unsmoothed
  {-0.006368f, -0.092282f, 0.681061f, 0.691083f, 0.000000f}, // f682; observed_unsmoothed
  {-0.016584f, -0.097123f, 0.684605f, 0.691150f, 0.000000f}, // f683; observed_unsmoothed
  {-0.005135f, -0.079954f, 0.697141f, 0.690153f, 0.000000f}, // f684; observed_unsmoothed
  {-0.000676f, -0.071025f, 0.699520f, 0.701184f, 0.000000f}, // f685; observed_unsmoothed
  {-0.000640f, -0.070341f, 0.703106f, 0.695031f, 0.000000f}, // f686; observed_unsmoothed
  {0.002199f, -0.061562f, 0.695657f, 0.693528f, 0.000000f}, // f687; observed_unsmoothed
  {-0.032468f, -0.007604f, 0.666857f, 0.663831f, 0.000000f}, // f688; observed_unsmoothed
  {-0.047026f, 0.094483f, 0.628825f, 0.680529f, 0.000000f}, // f689; observed_unsmoothed
  {-0.033828f, 0.106276f, 0.631080f, 0.676686f, 0.000000f}, // f690; observed_unsmoothed
  {0.004595f, 0.101757f, 0.635139f, 0.675033f, 0.000000f}, // f691; observed_unsmoothed
  {-0.012701f, 0.104870f, 0.652513f, 0.669699f, 0.000000f}, // f692; observed_unsmoothed
  {-0.012291f, 0.106318f, 0.648989f, 0.674565f, 0.000000f}, // f693; observed_unsmoothed
  {-0.062309f, 0.069932f, 0.658782f, 0.675993f, 0.140000f}, // f694; interpolated_during_occlusion
  {-0.112326f, 0.033546f, 0.668575f, 0.677420f, 0.620000f}, // f695; interpolated_during_occlusion
  {-0.162343f, -0.002839f, 0.678368f, 0.678848f, 0.900000f}, // f696; interpolated_during_occlusion
  {-0.212360f, -0.039225f, 0.688161f, 0.680276f, 0.820000f}, // f697; interpolated_during_occlusion
  {-0.262377f, -0.075611f, 0.697954f, 0.681703f, 0.460000f}, // f698; interpolated_during_occlusion
  {-0.312395f, -0.111997f, 0.707748f, 0.683131f, 0.160000f}, // f699; interpolated_during_occlusion
  {-0.362412f, -0.148383f, 0.717541f, 0.684559f, 0.000000f}, // f700; observed_unsmoothed
  {-0.374163f, -0.149452f, 0.729943f, 0.689809f, 0.000000f}, // f701; observed_unsmoothed
  {-0.372696f, -0.150375f, 0.729244f, 0.689172f, 0.000000f}, // f702; observed_unsmoothed
  {-0.375542f, -0.162517f, 0.724002f, 0.687555f, 0.000000f}, // f703; observed_unsmoothed
  {-0.378670f, -0.168971f, 0.721799f, 0.686362f, 0.000000f}, // f704; observed_unsmoothed
  {-0.405370f, -0.173942f, 0.694725f, 0.687241f, 0.000000f}, // f705; observed_unsmoothed
  {-0.431981f, -0.180086f, 0.664624f, 0.698529f, 0.000000f}, // f706; observed_unsmoothed
  {-0.479817f, -0.186581f, 0.708045f, 0.714328f, 0.000000f}, // f707; observed_unsmoothed
  {-0.488695f, -0.190623f, 0.718847f, 0.698613f, 0.000000f}, // f708; observed_unsmoothed
  {-0.474487f, -0.178965f, 0.703827f, 0.691262f, 0.000000f}, // f709; observed_unsmoothed
  {-0.483374f, -0.177593f, 0.709251f, 0.696955f, 0.000000f}, // f710; observed_unsmoothed
  {-0.479539f, -0.170661f, 0.707315f, 0.690721f, 0.000000f}, // f711; observed_unsmoothed
  {-0.480974f, -0.164151f, 0.708651f, 0.692654f, 0.000000f}, // f712; observed_unsmoothed
  {-0.571370f, -0.054147f, 0.759259f, 0.711759f, 0.000000f}, // f713; observed_unsmoothed
  {-0.687456f, 0.018498f, 0.853345f, 0.748839f, 0.000000f}, // f714; observed_unsmoothed
  {-0.645504f, 0.097898f, 0.806987f, 0.726560f, 0.000000f}, // f715; observed_unsmoothed
  {-0.647984f, 0.113957f, 0.802856f, 0.711787f, 0.000000f}, // f716; observed_unsmoothed
  {-0.691235f, 0.109070f, 0.840722f, 0.711979f, 0.000000f}, // f717; observed_unsmoothed
  {-0.705364f, 0.118267f, 0.851191f, 0.721299f, 0.000000f}, // f718; observed_unsmoothed
  {-0.685347f, 0.121567f, 0.828893f, 0.720764f, 0.000000f}, // f719; observed_unsmoothed
  {-0.707909f, 0.122360f, 0.850898f, 0.726576f, 0.000000f}, // f720; observed_unsmoothed
  {-0.720369f, 0.126888f, 0.873610f, 0.722398f, 0.000000f}, // f721; observed_unsmoothed
  {-0.595533f, 0.272504f, 0.764496f, 0.719557f, 0.000000f}, // f722; observed_unsmoothed
  {-0.571341f, 0.290659f, 0.757330f, 0.740033f, 0.000000f}, // f723; observed_unsmoothed
  {-0.568328f, 0.308507f, 0.735962f, 0.737833f, 0.000000f}, // f724; observed_unsmoothed
  {-0.562785f, 0.298760f, 0.725183f, 0.736618f, 0.000000f}, // f725; observed_unsmoothed
  {-0.588080f, 0.292308f, 0.762499f, 0.734365f, 0.000000f}, // f726; observed_unsmoothed
  {-0.572929f, 0.279664f, 0.743603f, 0.729631f, 0.000000f}, // f727; observed_unsmoothed
  {-0.600406f, 0.295858f, 0.771292f, 0.761817f, 0.000000f}, // f728; observed_unsmoothed
  {-0.620666f, 0.334805f, 0.788259f, 0.799923f, 0.000000f}, // f729; observed_unsmoothed
};
static constexpr ReferenceClip FIRST_LEFT_DOWN_ARC = {
  FIRST_LEFT_DOWN_ARC_SAMPLES, 54, 676, 30, "first_left_down_arc"
};

static constexpr ReferenceSample FIRST_THREE_BLINK_SCAN_SAMPLES[] = {
  {-0.300758f, 0.020216f, 0.705782f, 0.727606f, 0.000000f}, // f1026; observed_unsmoothed
  {-0.309560f, 0.008780f, 0.717494f, 0.726375f, 0.000000f}, // f1027; observed_unsmoothed
  {-0.291335f, 0.027144f, 0.704019f, 0.749017f, 0.000000f}, // f1028; observed_unsmoothed
  {-0.317475f, 0.018988f, 0.730402f, 0.738645f, 0.000000f}, // f1029; observed_unsmoothed
  {-0.309061f, 0.020760f, 0.733813f, 0.740824f, 0.000000f}, // f1030; observed_unsmoothed
  {-0.301433f, 0.015853f, 0.723022f, 0.742793f, 0.000000f}, // f1031; observed_unsmoothed
  {-0.333037f, 0.001215f, 0.748931f, 0.741422f, 0.000000f}, // f1032; observed_unsmoothed
  {-0.320606f, -0.015914f, 0.709404f, 0.735756f, 0.000000f}, // f1033; observed_unsmoothed
  {-0.288243f, -0.009915f, 0.680751f, 0.756217f, 0.000000f}, // f1034; observed_unsmoothed
  {-0.316404f, -0.011743f, 0.690471f, 0.761900f, 0.000000f}, // f1035; observed_unsmoothed
  {-0.310870f, -0.024081f, 0.690682f, 0.759823f, 0.113363f}, // f1036; interpolated_during_occlusion
  {-0.305336f, -0.036419f, 0.690893f, 0.757745f, 1.000000f}, // f1037; interpolated_during_occlusion
  {-0.299802f, -0.048757f, 0.691104f, 0.755668f, 1.000000f}, // f1038; interpolated_during_occlusion
  {-0.294268f, -0.061095f, 0.691316f, 0.753590f, 0.516766f}, // f1039; interpolated_during_occlusion
  {-0.288734f, -0.073433f, 0.691527f, 0.751513f, 0.258139f}, // f1040; interpolated_during_occlusion
  {-0.283200f, -0.085770f, 0.691738f, 0.749435f, 0.000000f}, // f1041; observed_unsmoothed
  {-0.262374f, -0.107764f, 0.676317f, 0.721369f, 0.000000f}, // f1042; observed_unsmoothed
  {-0.226149f, -0.101939f, 0.666077f, 0.726128f, 0.000000f}, // f1043; observed_unsmoothed
  {-0.234448f, -0.111354f, 0.665533f, 0.719987f, 0.000000f}, // f1044; observed_unsmoothed
  {-0.234586f, -0.129522f, 0.666529f, 0.695377f, 0.000000f}, // f1045; observed_unsmoothed
  {-0.246395f, -0.128440f, 0.673415f, 0.702157f, 0.000000f}, // f1046; observed_unsmoothed
  {-0.243515f, -0.118661f, 0.652477f, 0.710770f, 0.000000f}, // f1047; observed_unsmoothed
  {-0.296167f, -0.132774f, 0.681712f, 0.694954f, 0.000000f}, // f1048; observed_unsmoothed
  {-0.283834f, -0.126128f, 0.658870f, 0.687488f, 0.000000f}, // f1049; observed_unsmoothed
  {-0.289486f, -0.109719f, 0.657771f, 0.705153f, 0.000000f}, // f1050; observed_unsmoothed
  {-0.286112f, -0.099491f, 0.646436f, 0.707255f, 0.000000f}, // f1051; observed_unsmoothed
  {-0.314905f, -0.107183f, 0.661167f, 0.706592f, 0.000000f}, // f1052; observed_unsmoothed
  {-0.317363f, -0.103547f, 0.662246f, 0.703156f, 0.000000f}, // f1053; observed_unsmoothed
  {-0.317215f, -0.108854f, 0.661814f, 0.702889f, 0.599552f}, // f1054; interpolated_during_occlusion
  {-0.317067f, -0.114161f, 0.661382f, 0.702623f, 1.000000f}, // f1055; interpolated_during_occlusion
  {-0.316920f, -0.119468f, 0.660949f, 0.702356f, 1.000000f}, // f1056; interpolated_during_occlusion
  {-0.316772f, -0.124776f, 0.660517f, 0.702090f, 0.494470f}, // f1057; interpolated_during_occlusion
  {-0.316624f, -0.130083f, 0.660085f, 0.701824f, 0.086188f}, // f1058; interpolated_during_occlusion
  {-0.316476f, -0.135390f, 0.659652f, 0.701557f, 0.000000f}, // f1059; observed_unsmoothed
  {-0.267826f, -0.118416f, 0.651085f, 0.692508f, 0.000000f}, // f1060; observed_unsmoothed
  {-0.125172f, -0.090750f, 0.664331f, 0.698321f, 0.000000f}, // f1061; observed_unsmoothed
  {-0.031234f, -0.070295f, 0.662505f, 0.702501f, 0.000000f}, // f1062; observed_unsmoothed
  {0.166483f, -0.037776f, 0.665894f, 0.701437f, 0.000000f}, // f1063; observed_unsmoothed
  {0.161966f, -0.043964f, 0.649626f, 0.702880f, 0.000000f}, // f1064; observed_unsmoothed
  {0.158051f, -0.048994f, 0.656571f, 0.695814f, 0.000000f}, // f1065; observed_unsmoothed
  {0.119255f, -0.026381f, 0.648992f, 0.706200f, 0.000000f}, // f1066; observed_unsmoothed
  {0.116713f, -0.021209f, 0.649650f, 0.717727f, 0.000000f}, // f1067; observed_unsmoothed
  {0.082633f, 0.001720f, 0.663806f, 0.729965f, 0.000000f}, // f1068; observed_unsmoothed
  {0.030364f, 0.005369f, 0.688281f, 0.731555f, 0.000000f}, // f1069; observed_unsmoothed
  {0.028703f, 0.005230f, 0.690235f, 0.733911f, 0.061003f}, // f1070; interpolated_during_occlusion
  {0.027041f, 0.005090f, 0.692189f, 0.736266f, 1.000000f}, // f1071; interpolated_during_occlusion
  {0.025380f, 0.004951f, 0.694142f, 0.738622f, 1.000000f}, // f1072; interpolated_during_occlusion
  {0.023719f, 0.004812f, 0.696096f, 0.740978f, 0.644778f}, // f1073; interpolated_during_occlusion
  {0.022058f, 0.004673f, 0.698050f, 0.743333f, 0.252310f}, // f1074; interpolated_during_occlusion
  {0.020397f, 0.004534f, 0.700004f, 0.745689f, 0.000000f}, // f1075; observed_unsmoothed
};
static constexpr ReferenceClip FIRST_THREE_BLINK_SCAN = {
  FIRST_THREE_BLINK_SCAN_SAMPLES, 50, 1026, 30, "first_three_blink_scan"
};

static constexpr ReferenceSample FIRST_BLINK_THEN_RIGHT_SAMPLES[] = {
  {-0.317363f, -0.103547f, 0.662246f, 0.703156f, 0.000000f}, // f1053; observed_unsmoothed
  {-0.317215f, -0.108854f, 0.661814f, 0.702889f, 0.599552f}, // f1054; interpolated_during_occlusion
  {-0.317067f, -0.114161f, 0.661382f, 0.702623f, 1.000000f}, // f1055; interpolated_during_occlusion
  {-0.316920f, -0.119468f, 0.660949f, 0.702356f, 1.000000f}, // f1056; interpolated_during_occlusion
  {-0.316772f, -0.124776f, 0.660517f, 0.702090f, 0.494470f}, // f1057; interpolated_during_occlusion
  {-0.316624f, -0.130083f, 0.660085f, 0.701824f, 0.086188f}, // f1058; interpolated_during_occlusion
  {-0.316476f, -0.135390f, 0.659652f, 0.701557f, 0.000000f}, // f1059; observed_unsmoothed
  {-0.267826f, -0.118416f, 0.651085f, 0.692508f, 0.000000f}, // f1060; observed_unsmoothed
  {-0.125172f, -0.090750f, 0.664331f, 0.698321f, 0.000000f}, // f1061; observed_unsmoothed
  {-0.031234f, -0.070295f, 0.662505f, 0.702501f, 0.000000f}, // f1062; observed_unsmoothed
  {0.166483f, -0.037776f, 0.665894f, 0.701437f, 0.000000f}, // f1063; observed_unsmoothed
  {0.161966f, -0.043964f, 0.649626f, 0.702880f, 0.000000f}, // f1064; observed_unsmoothed
  {0.158051f, -0.048994f, 0.656571f, 0.695814f, 0.000000f}, // f1065; observed_unsmoothed
  {0.119255f, -0.026381f, 0.648992f, 0.706200f, 0.000000f}, // f1066; observed_unsmoothed
  {0.116713f, -0.021209f, 0.649650f, 0.717727f, 0.000000f}, // f1067; observed_unsmoothed
  {0.082633f, 0.001720f, 0.663806f, 0.729965f, 0.000000f}, // f1068; observed_unsmoothed
  {0.030364f, 0.005369f, 0.688281f, 0.731555f, 0.000000f}, // f1069; observed_unsmoothed
};
static constexpr ReferenceClip FIRST_BLINK_THEN_RIGHT = {
  FIRST_BLINK_THEN_RIGHT_SAMPLES, 17, 1053, 30, "first_blink_then_right"
};

static constexpr ReferenceSample FIRST_UPWARD_TURN_SAMPLES[] = {
  {0.020397f, 0.004534f, 0.700004f, 0.745689f, 0.000000f}, // f1075; observed_unsmoothed
  {0.020538f, 0.004197f, 0.707936f, 0.747708f, 0.000000f}, // f1076; observed_unsmoothed
  {0.014970f, 0.002809f, 0.709430f, 0.739404f, 0.000000f}, // f1077; observed_unsmoothed
  {-0.001700f, -0.010171f, 0.716955f, 0.760321f, 0.000000f}, // f1078; observed_unsmoothed
  {-0.008122f, -0.003929f, 0.725500f, 0.756806f, 0.000000f}, // f1079; observed_unsmoothed
  {-0.006244f, -0.022414f, 0.707150f, 0.758230f, 0.000000f}, // f1080; observed_unsmoothed
  {-0.028192f, -0.040181f, 0.717087f, 0.761002f, 0.000000f}, // f1081; observed_unsmoothed
  {-0.032831f, -0.037563f, 0.727804f, 0.760188f, 0.000000f}, // f1082; observed_unsmoothed
  {-0.029859f, -0.037097f, 0.717558f, 0.766758f, 0.000000f}, // f1083; observed_unsmoothed
  {-0.025822f, -0.048765f, 0.716054f, 0.762476f, 0.000000f}, // f1084; observed_unsmoothed
  {0.006333f, -0.062533f, 0.724197f, 0.769521f, 0.000000f}, // f1085; observed_unsmoothed
  {0.064114f, -0.144093f, 0.727641f, 0.764386f, 0.000000f}, // f1086; observed_unsmoothed
  {0.082927f, -0.181407f, 0.739218f, 0.763713f, 0.000000f}, // f1087; observed_unsmoothed
  {0.084877f, -0.191489f, 0.740806f, 0.756392f, 0.000000f}, // f1088; observed_unsmoothed
  {0.085382f, -0.194800f, 0.745318f, 0.762904f, 0.000000f}, // f1089; observed_unsmoothed
  {0.089388f, -0.214427f, 0.732398f, 0.779097f, 0.000000f}, // f1090; observed_unsmoothed
  {0.094548f, -0.211045f, 0.743785f, 0.765457f, 0.000000f}, // f1091; observed_unsmoothed
  {0.099654f, -0.208054f, 0.733571f, 0.777559f, 0.000000f}, // f1092; observed_unsmoothed
};
static constexpr ReferenceClip FIRST_UPWARD_TURN = {
  FIRST_UPWARD_TURN_SAMPLES, 18, 1075, 30, "first_upward_turn"
};

static constexpr ReferenceSample FIRST_BLINK_REORIENT_LEFT_SAMPLES[] = {
  {0.089388f, -0.214427f, 0.732398f, 0.779097f, 0.000000f}, // f1090; observed_unsmoothed
  {0.094548f, -0.211045f, 0.743785f, 0.765457f, 0.000000f}, // f1091; observed_unsmoothed
  {0.099654f, -0.208054f, 0.733571f, 0.777559f, 0.000000f}, // f1092; observed_unsmoothed
  {0.052962f, -0.166615f, 0.733287f, 0.774113f, 0.232284f}, // f1093; interpolated_during_occlusion
  {0.006271f, -0.125175f, 0.733003f, 0.770667f, 0.795532f}, // f1094; interpolated_during_occlusion
  {-0.040421f, -0.083736f, 0.732719f, 0.767221f, 1.000000f}, // f1095; interpolated_during_occlusion
  {-0.087112f, -0.042296f, 0.732435f, 0.763775f, 0.457697f}, // f1096; interpolated_during_occlusion
  {-0.133803f, -0.000857f, 0.732152f, 0.760329f, 0.246423f}, // f1097; interpolated_during_occlusion
  {-0.180495f, 0.040582f, 0.731868f, 0.756883f, 0.000000f}, // f1098; observed_unsmoothed
  {-0.175162f, 0.038427f, 0.734588f, 0.751597f, 0.000000f}, // f1099; observed_unsmoothed
  {-0.166088f, 0.034994f, 0.715203f, 0.770440f, 0.000000f}, // f1100; observed_unsmoothed
  {-0.186173f, 0.024860f, 0.731236f, 0.730559f, 0.000000f}, // f1101; observed_unsmoothed
  {-0.182858f, 0.027861f, 0.720630f, 0.741650f, 0.000000f}, // f1102; observed_unsmoothed
  {-0.169706f, 0.025352f, 0.728227f, 0.743786f, 0.000000f}, // f1103; observed_unsmoothed
  {-0.183540f, 0.025894f, 0.730112f, 0.743213f, 0.000000f}, // f1104; observed_unsmoothed
  {-0.183565f, 0.037527f, 0.726942f, 0.745269f, 0.000000f}, // f1105; observed_unsmoothed
  {-0.181086f, 0.039781f, 0.725406f, 0.738439f, 0.000000f}, // f1106; observed_unsmoothed
  {-0.184837f, 0.045345f, 0.727961f, 0.744158f, 0.000000f}, // f1107; observed_unsmoothed
  {-0.176740f, 0.047072f, 0.702795f, 0.748334f, 0.000000f}, // f1108; observed_unsmoothed
  {-0.183891f, 0.047461f, 0.719860f, 0.736405f, 0.000000f}, // f1109; observed_unsmoothed
  {-0.183132f, 0.041734f, 0.715102f, 0.739078f, 0.000000f}, // f1110; observed_unsmoothed
  {-0.161633f, 0.060823f, 0.723054f, 0.743656f, 0.000000f}, // f1111; observed_unsmoothed
  {-0.162754f, 0.066030f, 0.724160f, 0.745674f, 0.000000f}, // f1112; observed_unsmoothed
  {-0.155673f, 0.060109f, 0.707893f, 0.746523f, 0.000000f}, // f1113; observed_unsmoothed
  {-0.155583f, 0.072331f, 0.711679f, 0.748032f, 0.000000f}, // f1114; observed_unsmoothed
  {-0.156431f, 0.079361f, 0.707941f, 0.753146f, 0.000000f}, // f1115; observed_unsmoothed
  {-0.157148f, 0.086462f, 0.717858f, 0.738663f, 0.000000f}, // f1116; observed_unsmoothed
  {-0.168242f, 0.077055f, 0.718255f, 0.739736f, 0.000000f}, // f1117; observed_unsmoothed
  {-0.171972f, 0.071943f, 0.719115f, 0.739168f, 0.000000f}, // f1118; observed_unsmoothed
  {-0.176205f, 0.074926f, 0.714841f, 0.751439f, 0.000000f}, // f1119; observed_unsmoothed
  {-0.184007f, 0.065374f, 0.710711f, 0.750549f, 0.000000f}, // f1120; observed_unsmoothed
  {-0.181936f, 0.062721f, 0.708019f, 0.747669f, 0.000000f}, // f1121; observed_unsmoothed
  {-0.192745f, 0.061884f, 0.701771f, 0.754865f, 0.000000f}, // f1122; observed_unsmoothed
};
static constexpr ReferenceClip FIRST_BLINK_REORIENT_LEFT = {
  FIRST_BLINK_REORIENT_LEFT_SAMPLES, 33, 1090, 30, "first_blink_reorient_left"
};

// Full source close-up for an explicit multi-direction look-around request.
static constexpr ReferenceSample FIRST_FULL_SCAN_SAMPLES[] = {
  {-0.300758f, 0.020216f, 0.705782f, 0.727606f, 0.000000f}, // f1026; observed_unsmoothed
  {-0.309560f, 0.008780f, 0.717494f, 0.726375f, 0.000000f}, // f1027; observed_unsmoothed
  {-0.291335f, 0.027144f, 0.704019f, 0.749017f, 0.000000f}, // f1028; observed_unsmoothed
  {-0.317475f, 0.018988f, 0.730402f, 0.738645f, 0.000000f}, // f1029; observed_unsmoothed
  {-0.309061f, 0.020760f, 0.733813f, 0.740824f, 0.000000f}, // f1030; observed_unsmoothed
  {-0.301433f, 0.015853f, 0.723022f, 0.742793f, 0.000000f}, // f1031; observed_unsmoothed
  {-0.333037f, 0.001215f, 0.748931f, 0.741422f, 0.000000f}, // f1032; observed_unsmoothed
  {-0.320606f, -0.015914f, 0.709404f, 0.735756f, 0.000000f}, // f1033; observed_unsmoothed
  {-0.288243f, -0.009915f, 0.680751f, 0.756217f, 0.000000f}, // f1034; observed_unsmoothed
  {-0.316404f, -0.011743f, 0.690471f, 0.761900f, 0.000000f}, // f1035; observed_unsmoothed
  {-0.310870f, -0.024081f, 0.690682f, 0.759823f, 0.113363f}, // f1036; interpolated_during_occlusion
  {-0.305336f, -0.036419f, 0.690893f, 0.757745f, 1.000000f}, // f1037; interpolated_during_occlusion
  {-0.299802f, -0.048757f, 0.691104f, 0.755668f, 1.000000f}, // f1038; interpolated_during_occlusion
  {-0.294268f, -0.061095f, 0.691316f, 0.753590f, 0.516766f}, // f1039; interpolated_during_occlusion
  {-0.288734f, -0.073433f, 0.691527f, 0.751513f, 0.258139f}, // f1040; interpolated_during_occlusion
  {-0.283200f, -0.085770f, 0.691738f, 0.749435f, 0.000000f}, // f1041; observed_unsmoothed
  {-0.262374f, -0.107764f, 0.676317f, 0.721369f, 0.000000f}, // f1042; observed_unsmoothed
  {-0.226149f, -0.101939f, 0.666077f, 0.726128f, 0.000000f}, // f1043; observed_unsmoothed
  {-0.234448f, -0.111354f, 0.665533f, 0.719987f, 0.000000f}, // f1044; observed_unsmoothed
  {-0.234586f, -0.129522f, 0.666529f, 0.695377f, 0.000000f}, // f1045; observed_unsmoothed
  {-0.246395f, -0.128440f, 0.673415f, 0.702157f, 0.000000f}, // f1046; observed_unsmoothed
  {-0.243515f, -0.118661f, 0.652477f, 0.710770f, 0.000000f}, // f1047; observed_unsmoothed
  {-0.296167f, -0.132774f, 0.681712f, 0.694954f, 0.000000f}, // f1048; observed_unsmoothed
  {-0.283834f, -0.126128f, 0.658870f, 0.687488f, 0.000000f}, // f1049; observed_unsmoothed
  {-0.289486f, -0.109719f, 0.657771f, 0.705153f, 0.000000f}, // f1050; observed_unsmoothed
  {-0.286112f, -0.099491f, 0.646436f, 0.707255f, 0.000000f}, // f1051; observed_unsmoothed
  {-0.314905f, -0.107183f, 0.661167f, 0.706592f, 0.000000f}, // f1052; observed_unsmoothed
  {-0.317363f, -0.103547f, 0.662246f, 0.703156f, 0.000000f}, // f1053; observed_unsmoothed
  {-0.317215f, -0.108854f, 0.661814f, 0.702889f, 0.599552f}, // f1054; interpolated_during_occlusion
  {-0.317067f, -0.114161f, 0.661382f, 0.702623f, 1.000000f}, // f1055; interpolated_during_occlusion
  {-0.316920f, -0.119468f, 0.660949f, 0.702356f, 1.000000f}, // f1056; interpolated_during_occlusion
  {-0.316772f, -0.124776f, 0.660517f, 0.702090f, 0.494470f}, // f1057; interpolated_during_occlusion
  {-0.316624f, -0.130083f, 0.660085f, 0.701824f, 0.086188f}, // f1058; interpolated_during_occlusion
  {-0.316476f, -0.135390f, 0.659652f, 0.701557f, 0.000000f}, // f1059; observed_unsmoothed
  {-0.267826f, -0.118416f, 0.651085f, 0.692508f, 0.000000f}, // f1060; observed_unsmoothed
  {-0.125172f, -0.090750f, 0.664331f, 0.698321f, 0.000000f}, // f1061; observed_unsmoothed
  {-0.031234f, -0.070295f, 0.662505f, 0.702501f, 0.000000f}, // f1062; observed_unsmoothed
  {0.166483f, -0.037776f, 0.665894f, 0.701437f, 0.000000f}, // f1063; observed_unsmoothed
  {0.161966f, -0.043964f, 0.649626f, 0.702880f, 0.000000f}, // f1064; observed_unsmoothed
  {0.158051f, -0.048994f, 0.656571f, 0.695814f, 0.000000f}, // f1065; observed_unsmoothed
  {0.119255f, -0.026381f, 0.648992f, 0.706200f, 0.000000f}, // f1066; observed_unsmoothed
  {0.116713f, -0.021209f, 0.649650f, 0.717727f, 0.000000f}, // f1067; observed_unsmoothed
  {0.082633f, 0.001720f, 0.663806f, 0.729965f, 0.000000f}, // f1068; observed_unsmoothed
  {0.030364f, 0.005369f, 0.688281f, 0.731555f, 0.000000f}, // f1069; observed_unsmoothed
  {0.028703f, 0.005230f, 0.690235f, 0.733911f, 0.061003f}, // f1070; interpolated_during_occlusion
  {0.027041f, 0.005090f, 0.692189f, 0.736266f, 1.000000f}, // f1071; interpolated_during_occlusion
  {0.025380f, 0.004951f, 0.694142f, 0.738622f, 1.000000f}, // f1072; interpolated_during_occlusion
  {0.023719f, 0.004812f, 0.696096f, 0.740978f, 0.644778f}, // f1073; interpolated_during_occlusion
  {0.022058f, 0.004673f, 0.698050f, 0.743333f, 0.252310f}, // f1074; interpolated_during_occlusion
  {0.020397f, 0.004534f, 0.700004f, 0.745689f, 0.000000f}, // f1075; observed_unsmoothed
  {0.020538f, 0.004197f, 0.707936f, 0.747708f, 0.000000f}, // f1076; observed_unsmoothed
  {0.014970f, 0.002809f, 0.709430f, 0.739404f, 0.000000f}, // f1077; observed_unsmoothed
  {-0.001700f, -0.010171f, 0.716955f, 0.760321f, 0.000000f}, // f1078; observed_unsmoothed
  {-0.008122f, -0.003929f, 0.725500f, 0.756806f, 0.000000f}, // f1079; observed_unsmoothed
  {-0.006244f, -0.022414f, 0.707150f, 0.758230f, 0.000000f}, // f1080; observed_unsmoothed
  {-0.028192f, -0.040181f, 0.717087f, 0.761002f, 0.000000f}, // f1081; observed_unsmoothed
  {-0.032831f, -0.037563f, 0.727804f, 0.760188f, 0.000000f}, // f1082; observed_unsmoothed
  {-0.029859f, -0.037097f, 0.717558f, 0.766758f, 0.000000f}, // f1083; observed_unsmoothed
  {-0.025822f, -0.048765f, 0.716054f, 0.762476f, 0.000000f}, // f1084; observed_unsmoothed
  {0.006333f, -0.062533f, 0.724197f, 0.769521f, 0.000000f}, // f1085; observed_unsmoothed
  {0.064114f, -0.144093f, 0.727641f, 0.764386f, 0.000000f}, // f1086; observed_unsmoothed
  {0.082927f, -0.181407f, 0.739218f, 0.763713f, 0.000000f}, // f1087; observed_unsmoothed
  {0.084877f, -0.191489f, 0.740806f, 0.756392f, 0.000000f}, // f1088; observed_unsmoothed
  {0.085382f, -0.194800f, 0.745318f, 0.762904f, 0.000000f}, // f1089; observed_unsmoothed
  {0.089388f, -0.214427f, 0.732398f, 0.779097f, 0.000000f}, // f1090; observed_unsmoothed
  {0.094548f, -0.211045f, 0.743785f, 0.765457f, 0.000000f}, // f1091; observed_unsmoothed
  {0.099654f, -0.208054f, 0.733571f, 0.777559f, 0.000000f}, // f1092; observed_unsmoothed
  {0.052962f, -0.166615f, 0.733287f, 0.774113f, 0.232284f}, // f1093; interpolated_during_occlusion
  {0.006271f, -0.125175f, 0.733003f, 0.770667f, 0.795532f}, // f1094; interpolated_during_occlusion
  {-0.040421f, -0.083736f, 0.732719f, 0.767221f, 1.000000f}, // f1095; interpolated_during_occlusion
  {-0.087112f, -0.042296f, 0.732435f, 0.763775f, 0.457697f}, // f1096; interpolated_during_occlusion
  {-0.133803f, -0.000857f, 0.732152f, 0.760329f, 0.246423f}, // f1097; interpolated_during_occlusion
  {-0.180495f, 0.040582f, 0.731868f, 0.756883f, 0.000000f}, // f1098; observed_unsmoothed
  {-0.175162f, 0.038427f, 0.734588f, 0.751597f, 0.000000f}, // f1099; observed_unsmoothed
  {-0.166088f, 0.034994f, 0.715203f, 0.770440f, 0.000000f}, // f1100; observed_unsmoothed
  {-0.186173f, 0.024860f, 0.731236f, 0.730559f, 0.000000f}, // f1101; observed_unsmoothed
  {-0.182858f, 0.027861f, 0.720630f, 0.741650f, 0.000000f}, // f1102; observed_unsmoothed
  {-0.169706f, 0.025352f, 0.728227f, 0.743786f, 0.000000f}, // f1103; observed_unsmoothed
  {-0.183540f, 0.025894f, 0.730112f, 0.743213f, 0.000000f}, // f1104; observed_unsmoothed
  {-0.183565f, 0.037527f, 0.726942f, 0.745269f, 0.000000f}, // f1105; observed_unsmoothed
  {-0.181086f, 0.039781f, 0.725406f, 0.738439f, 0.000000f}, // f1106; observed_unsmoothed
  {-0.184837f, 0.045345f, 0.727961f, 0.744158f, 0.000000f}, // f1107; observed_unsmoothed
  {-0.176740f, 0.047072f, 0.702795f, 0.748334f, 0.000000f}, // f1108; observed_unsmoothed
  {-0.183891f, 0.047461f, 0.719860f, 0.736405f, 0.000000f}, // f1109; observed_unsmoothed
  {-0.183132f, 0.041734f, 0.715102f, 0.739078f, 0.000000f}, // f1110; observed_unsmoothed
  {-0.161633f, 0.060823f, 0.723054f, 0.743656f, 0.000000f}, // f1111; observed_unsmoothed
  {-0.162754f, 0.066030f, 0.724160f, 0.745674f, 0.000000f}, // f1112; observed_unsmoothed
  {-0.155673f, 0.060109f, 0.707893f, 0.746523f, 0.000000f}, // f1113; observed_unsmoothed
  {-0.155583f, 0.072331f, 0.711679f, 0.748032f, 0.000000f}, // f1114; observed_unsmoothed
  {-0.156431f, 0.079361f, 0.707941f, 0.753146f, 0.000000f}, // f1115; observed_unsmoothed
  {-0.157148f, 0.086462f, 0.717858f, 0.738663f, 0.000000f}, // f1116; observed_unsmoothed
  {-0.168242f, 0.077055f, 0.718255f, 0.739736f, 0.000000f}, // f1117; observed_unsmoothed
  {-0.171972f, 0.071943f, 0.719115f, 0.739168f, 0.000000f}, // f1118; observed_unsmoothed
  {-0.176205f, 0.074926f, 0.714841f, 0.751439f, 0.000000f}, // f1119; observed_unsmoothed
  {-0.184007f, 0.065374f, 0.710711f, 0.750549f, 0.000000f}, // f1120; observed_unsmoothed
  {-0.181936f, 0.062721f, 0.708019f, 0.747669f, 0.000000f}, // f1121; observed_unsmoothed
  {-0.192745f, 0.061884f, 0.701771f, 0.754865f, 0.000000f}, // f1122; observed_unsmoothed
};
static constexpr ReferenceClip FIRST_FULL_SCAN = {
  FIRST_FULL_SCAN_SAMPLES, 97, 1026, 30, "first_full_scan"
};

static constexpr BehaviorEntry ACCENT_ENTRIES[] = {
  {&FIRST_LEFT_DOWN_ARC, 1, FAMILY_ARC_LEFT, true},
  {&FIRST_THREE_BLINK_SCAN, 1, FAMILY_MULTI_BLINK, true},
  {&FIRST_BLINK_THEN_RIGHT, 1, FAMILY_RIGHT, true},
  {&FIRST_UPWARD_TURN, 1, FAMILY_UP, true},
  {&FIRST_BLINK_REORIENT_LEFT, 1, FAMILY_DIAGONAL, true},
  {&FIRST_FULL_SCAN, 1, FAMILY_SCAN, true},
};
constexpr unsigned ACCENT_ENTRY_COUNT = sizeof(ACCENT_ENTRIES)/sizeof(ACCENT_ENTRIES[0]);
} // namespace FocusBuddyEyes
