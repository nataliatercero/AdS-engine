add_executable(test_environment test_environment.cpp)
target_link_libraries(test_environment PRIVATE dmrg_core)
add_test(NAME test_environment COMMAND test_environment)

add_executable(test_mps test_mps.cpp)
target_link_libraries(test_mps PRIVATE dmrg_core)
add_test(NAME test_mps COMMAND test_mps)

add_executable(test_mpo test_mpo.cpp)
target_link_libraries(test_mpo PRIVATE dmrg_core)
add_test(NAME test_mpo COMMAND test_mpo)

add_executable(test_effective_hamiltonian test_effective_hamiltonian.cpp)
target_link_libraries(test_effective_hamiltonian PRIVATE dmrg_core)
add_test(NAME test_effective_hamiltonian COMMAND test_effective_hamiltonian)

add_executable(test_dmrg test_dmrg.cpp)
target_link_libraries(test_dmrg PRIVATE dmrg_core)
add_test(NAME test_dmrg COMMAND test_dmrg)

add_executable(test_entanglement test_entanglement.cpp)
target_link_libraries(test_entanglement PRIVATE dmrg_core)
add_test(NAME test_entanglement COMMAND test_entanglement)

add_executable(test_models test_models.cpp)
target_link_libraries(test_models PRIVATE dmrg_core)
add_test(NAME test_models COMMAND test_models)

add_executable(test_dynamics test_dynamics.cpp)
target_link_libraries(test_dynamics PRIVATE dmrg_core)
add_test(NAME test_dynamics COMMAND test_dynamics)
