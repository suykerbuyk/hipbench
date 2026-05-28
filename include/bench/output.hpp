#pragma once

#include "bench/types.hpp"

#include <iosfwd>
#include <string>

namespace bench {

void print_record_text(std::ostream& os, const BenchmarkRecord& record);
void append_record_csv(const BenchmarkRecord& record, const std::string& path);
void write_record_json(const BenchmarkRecord& record, const std::string& path);

}  // namespace bench
