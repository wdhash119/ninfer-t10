ninfer_add_test(ninfer_artifact_reader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reader.cpp"
  LIBRARIES ninfer_artifact)

ninfer_add_test(ninfer_artifact_selection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_selection.cpp"
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_artifact_gguf_catalog_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_catalog.cpp"
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_artifact_gguf_reader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_reader.cpp"
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_artifact_gguf_bundle_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_bundle.cpp"
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_artifact_derived_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_derived.cpp"
  LIBRARIES ninfer_artifact)
# A computed or cached weight has no range in a file of the release, so the materializer routes it the way
# it routes a compressed one. These checks place such a weight on a device, in pinned memory and in host
# bytes, and compare the bytes: that is the only way to tell "right length, wrong weight" apart from a
# load that went fine.
ninfer_add_test(ninfer_artifact_gguf_materialization_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_materialization.cpp"
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_artifact_ptq1_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ptq1.cpp"
  LIBRARIES ninfer_artifact)

ninfer_add_test(ninfer_artifact_permute_row_split_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_permute_row_split.cpp"
  LIBRARIES ninfer_artifact)

set_tests_properties(
  ninfer_artifact_permute_row_split_test
  ninfer_artifact_gguf_materialization_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Standalone: writer_interop.py runs it as an executable path, and the symbol wrapping below must not
# reach any other test.
if(MSVC)
  # MSVC has no link-time symbol wrapping; the CUDA fault-injection cases are compiled out.
  ninfer_add_test(ninfer_artifact_materialization_test STANDALONE
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_materialization.cpp"
    LIBRARIES ninfer_artifact)
else()
  ninfer_add_test(ninfer_artifact_materialization_test STANDALONE
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_materialization.cpp" "${CMAKE_CURRENT_LIST_DIR}/materialization_cuda_errors.cpp"
    LIBRARIES ninfer_artifact)
  target_compile_definitions(ninfer_artifact_materialization_test PRIVATE NINFER_TEST_LINK_WRAP=1)
  target_link_options(ninfer_artifact_materialization_test PRIVATE
    "LINKER:--wrap=cudaMalloc"
    "LINKER:--wrap=cudaMallocHost"
    "LINKER:--wrap=cudaHostAlloc"
    "LINKER:--wrap=cudaFree"
    "LINKER:--wrap=cudaFreeHost"
    "LINKER:--wrap=cudaEventCreateWithFlags"
    "LINKER:--wrap=cudaEventRecord"
    "LINKER:--wrap=cudaMemcpyAsync"
    "LINKER:--wrap=cudaStreamSynchronize")
endif()

add_test(NAME ninfer_artifact_writer_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/writer_interop.py"
    $<TARGET_FILE:ninfer_artifact_materialization_test>)

set_tests_properties(
  ninfer_artifact_writer_interop_test
  PROPERTIES SKIP_RETURN_CODE 77)

set_tests_properties(
  ninfer_artifact_materialization_test
  PROPERTIES SKIP_RETURN_CODE 77)

# A release this tree did not write: the byte comparison is against the file itself. Gated on an
# environment variable because the files it reads are multi-gigabyte downloads, not fixtures.
ninfer_add_test(ninfer_artifact_gguf_real_weights_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_real_weights.cpp"
  LIBRARIES ninfer_artifact)
set_tests_properties(
  ninfer_artifact_gguf_real_weights_test
  PROPERTIES SKIP_RETURN_CODE 77)

add_test(NAME ninfer_artifact_selected_upload_stress_test
  COMMAND ninfer_artifact_materialization_test --selected-stress)
set_tests_properties(ninfer_artifact_selected_upload_stress_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
