add_library(shifter_native_text STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/processing/native/unicode.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/processing/native/tokenizer.cpp"
  ${SHIFTER_SOURCE_ROOT}/third_party/utf8proc/utf8proc.c
)
shifter_native_internal_includes(shifter_native_text)
target_link_libraries(shifter_native_text PRIVATE shifter_native::json)
target_include_directories(shifter_native_text PRIVATE ${SHIFTER_SOURCE_ROOT}/third_party)
# utf8proc is built into a static library, so force its static export policy instead
# of the default dllimport path on MSVC.
target_compile_definitions(shifter_native_text PRIVATE UTF8PROC_STATIC)
