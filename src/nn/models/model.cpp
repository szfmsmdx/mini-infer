#include "mini_infer/nn/models/model.h"
#include "mini_infer/io/model_loader.h"

namespace mtensor {

void Model::save(const std::filesystem::path& directory) const {
    SaveModel(directory, *this);
}

} // namespace mtensor
