// Stubs linked in when a backend is not built, so the tools still compile.
#include "pcp/pipeline.hpp"

namespace pcp {

#ifndef PCP_HAVE_PCL
std::unique_ptr<Pipeline> make_pcl_pipeline(const Params&) { return nullptr; }
#endif

#ifndef PCP_HAVE_CUDA
std::unique_ptr<Pipeline> make_gpu_pipeline(const Params&, size_t) { return nullptr; }
#endif

}  // namespace pcp
