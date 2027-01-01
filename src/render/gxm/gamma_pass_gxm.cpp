#if defined(__vita__)
// GammaPass on the Vita: none yet (the frame is drawn straight to the display; a gamma other than 1 is not applied).
#include "render/gamma_pass.h"

#include "render/gpu_context.h"

namespace gt3r::render {

GammaPass::GammaPass(GpuContext& ctx) : ctx_(ctx), renderer_(ctx.renderer2d()) {}
GammaPass::~GammaPass() = default;
bool GammaPass::begin(int, int) { return false; }
void GammaPass::end(float) {}

} // namespace gt3r::render

#endif
