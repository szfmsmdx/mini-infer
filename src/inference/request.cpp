#include <algorithm>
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

std::int32_t* Request::copy_input_tokens(std::int32_t* dst, std::size_t start, std::size_t count) const {
    if (start > token_ids_.size() || count > token_ids_.size() - start) {
        throw std::out_of_range("Input tokens exceed request length");
    }
    if (count == 0) return dst;
    return std::copy_n(token_ids_.data() + start, count, dst);
}

void Request::append_token(std::int32_t token_id) {
    token_ids_.push_back(token_id);
}

} // namespace mtensor
