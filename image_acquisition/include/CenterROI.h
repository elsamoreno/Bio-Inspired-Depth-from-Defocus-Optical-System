#pragma once
#include <stdexcept>

// Fixed middle third, in full-resolution image coordinates.
struct CenterRect { int x,y,w,h; };
inline CenterRect centerRect(int width,int height) {
    if(width<24 || height<24) throw std::runtime_error("Image too small for central ROI");
    const int w=width/3,h=height/3;
    return {(width-w)/2,(height-h)/2,w,h};
}
inline constexpr const char* centerROIProtocol = "center_third_v1";
