#include <limits>
#include <stdexcept>
#include <utility>

#include "inference/request.h"
#include "utils/logger.h"

namespace mtensor {

RequestResult RequestResult::error(std::string reason, std::optional<RequestId> id) {
    logger.warn(id ? "Request " + std::to_string(*id) + ": " + reason : reason);
    return {id, RequestStatus::kError, std::nullopt, std::move(reason)};
}

Request::Request(std::vector<std::int32_t> prompt, std::size_t max_new_token)
    : req_id_(next_id_++), max_new_token_(max_new_token), token_ids_(std::move(prompt)),
      prompt_len_(token_ids_.size()) {}

Tensor Request::next_input_tokens(std::size_t count, Device device) const {
    if (count > token_ids_.size() - num_computed_tokens_) {
        throw std::out_of_range("Scheduled token count exceeds the uncomputed token count");
    }
    if (count == 0) return {};
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::out_of_range("Scheduled token count exceeds the Tensor dimension range");
    }
    return Tensor(token_ids_.data() + num_computed_tokens_, {static_cast<int>(count)}, Dtype::kInt32, device);
}

void Request::mark_tokens_computed(std::size_t count) {
    if (count > token_ids_.size() - num_computed_tokens_) {
        throw std::out_of_range("Computed token count exceeds the uncomputed token count");
    }
    num_computed_tokens_ += count;
}

void Request::append_token(std::int32_t token_id) {
    token_ids_.push_back(token_id);
}

} // namespace mtensor
