// From an x86 MSVC Native Tools prompt, run
// cl /std:c++20 /EHsc /O2 /W4 /WX /Isrc tests\vehicle_camera.cpp && vehicle_camera.exe
#ifdef NDEBUG
#error This test requires assertions
#endif
#include "input/camera_1000hz.h"

#include <cassert>

int main()
{
	using namespace mc::input;
	const float prev[3] = {100.0f, 20.0f, 5.0f};
	const float curr[3] = {101.0f, 18.0f, 5.5f};
	const float next[3] = {102.0f, 16.0f, 6.0f};
	const float late = 1.0f - MapSmoothAlpha(2.0f);
	float target[3]{};
	constexpr int16_t vehicleModes[] = {3, 18, 22};
	for (int16_t mode : vehicleModes) {
		InterpolateCameraTarget(mode, prev, curr, 0.5f, target);
		assert(target[0] == 100.5f && target[1] == 19.0f && target[2] == 5.25f);

		// On a delayed tick the vehicle is still at curr. The next tick must start there too.
		float handoff[3]{};
		InterpolateCameraTarget(mode, prev, curr, late, handoff);
		InterpolateCameraTarget(mode, handoff, next, 1.0f, target);
		for (int axis = 0; axis < 3; ++axis) assert(target[axis] == curr[axis]);
	}

	InterpolateCameraTarget(4, prev, curr, late, target);
	assert(target[0] > curr[0] && target[1] < curr[1]);
}
