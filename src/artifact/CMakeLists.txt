find_path(NINFER_ZSTD_INCLUDE_DIR zstd.h REQUIRED)
find_library(NINFER_ZSTD_LIBRARY NAMES zstd libzstd REQUIRED)

add_library(ninfer_artifact STATIC
  schema.cpp
  formats.cpp
  layouts.cpp
  derived.cpp
  sidecar.cpp
  xxh3.cpp
  compression.cpp
  bundle.cpp
  file_io.cpp
  gds_io.cpp
  gguf_catalog.cpp
  reader.cpp
  binder.cpp
  materializer.cpp
  selection.cpp
  transcode.cpp
  permute_row_split.cu
  views.cpp
)
ninfer_internal_includes(ninfer_artifact)
target_include_directories(ninfer_artifact PRIVATE "${NINFER_ZSTD_INCLUDE_DIR}")
target_link_libraries(ninfer_artifact PUBLIC ninfer_core ninfer::json PRIVATE "${NINFER_ZSTD_LIBRARY}" ${CMAKE_DL_LIBS})
