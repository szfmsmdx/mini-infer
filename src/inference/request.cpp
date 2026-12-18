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

Tensor Request::input_tokens(std::size_t start, std::size_t count, Device device) const {
    if (start > token_ids_.size() || count > token_ids_.size() - start) {
        throw std::out_of_range("Input tokens exceed request length");
    }
    if (count == 0) return {};
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::out_of_range("Scheduled token count exceeds the Tensor dimension range");
    }
    return Tensor(token_ids_.data() + start, {static_cast<int>(count)}, Dtype::kInt32, device);
}

void Request::append_token(std::int32_t token_id) {
    token_ids_.push_back(token_id);
}

} // namespace mtensor
