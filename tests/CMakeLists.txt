add_executable(test_environment test_environment.cpp)
target_link_libraries(test_environment PRIVATE dmrg_core)
add_test(NAME test_environment COMMAND test_environment)

add_executable(test_mps test_mps.cpp)
target_link_libraries(test_mps PRIVATE dmrg_core)
add_test(NAME test_mps COMMAND test_mps)

add_executable(test_mpo test_mpo.cpp)
target_link_libraries(test_mpo PRIVATE dmrg_core)
add_test(NAME test_mpo COMMAND test_mpo)
