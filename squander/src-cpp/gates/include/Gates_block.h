/*
Created on Fri Jun 26 14:13:26 2020
Copyright 2020 Peter Rakyta, Ph.D.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

@author: Peter Rakyta, Ph.D.
*/
/*! \file Gates_block.h
    \brief Header file for a class responsible for grouping gates into subcircuits. (Subcircuits can be nested)
*/

#ifndef GATES_BLOCK_H
#define GATES_BLOCK_H

#include <vector>
#include <map>
#include <tbb/spin_mutex.h>
#include "common.h"
#include "matrix_real.h"
#include "matrix_real_any.h"
#include "matrix_any.h"
#include "CROT.h"
#include "Gate.h"
#include "utils.hpp"

#ifdef __DFE__
#include "common_DFE.h"
#endif

/**
@brief A class responsible for grouping two-qubit (CNOT,CZ,CH) and one-qubit gates into layers
*/
class Gates_block :  public Gate {


protected:
    /// The list of stored gates
    std::vector<Gate*> gates;
    /// number of gate layers
    int layer_num;
    
    
    /// maximal number of qubits in partitions
    int min_fusion;
    SmartAtomicPtr<Gates_block> fusion_block;
    mutable bool involved_qubits_cache_valid;
    mutable bool involved_target_qubits_cache_valid;
    mutable std::vector<int> involved_qubits_cache;
    mutable std::vector<int> involved_target_qubits_cache;
    mutable std::shared_ptr<tbb::spin_mutex> involved_qubits_cache_mutex;

    void invalidate_structure_cache();

public:

/**
@brief Default constructor of the class.
*/
Gates_block();

/**
@brief Constructor of the class.
@param qbit_num_in The number of qubits in the unitaries
*/
Gates_block(int qbit_num_in);


/**
@brief Destructor of the class.
*/
~Gates_block() override;

/**
@brief Call to release the stored gates
*/
void release_gates();

/**
@brief Call to release one gate in the list
*/
void release_gate( int idx);

/**
@brief Call to retrieve the gate matrix (Which is the product of all the gate matrices stored in the gate block)
@param parameters An array pointing to the parameters of the gates
@return Returns with the gate matrix
*/
Matrix get_matrix( Matrix_real& parameters ) override;

/**
@brief Call to retrieve the gate matrix (Which is the product of all the gate matrices stored in the gate block)
@param parameters An array pointing to the parameters of the gates
@param parallel Set 0 for sequential execution, 1 for parallel execution with OpenMP and 2 for parallel with TBB (optional)
@return Returns with the gate matrix
*/
Matrix get_matrix( Matrix_real& parameters, int parallel ) override;

Matrix_float get_matrix( Matrix_real_float& parameters );

Matrix_float get_matrix( Matrix_real_float& parameters, int parallel ) override;


/**
@brief Call to apply the gate on the input array/matrix by U3*input
@param parameters An array of parameters to calculate the matrix of the U3 gate.
@param inputs The input array on which the gate is applied
@param parallel Set 0 for sequential execution, 1 for parallel execution with OpenMP and 2 for parallel with TBB (optional)
*/
void apply_to_list( Matrix_real& parameters, std::vector<Matrix>& inputs, int parallel ) override;

void apply_to_list( Matrix_real_float& parameters, std::vector<Matrix_float>& inputs, int parallel ) override;

/**
@brief Call to apply the gate on the input array/matrix Gates_block*input
@param parameters An array of the input parameters.
@param input The input array on which the gate is applied
@param parallel Set 0 for sequential execution, 1 for parallel execution with OpenMP and 2 for parallel with TBB (optional)
*/
virtual void apply_to( Matrix_real& parameters_mtx, Matrix& input, int parallel=0 ) override;

virtual void apply_to_inner( Matrix_real& parameters_mtx, const Matrix_real& precomputed_sincos, Matrix& input, int parallel=0 ) override;

virtual void apply_to( Matrix_float& input, int parallel=0 ) override;

virtual void apply_to( Matrix_real_float& parameters_mtx, Matrix_float& input, int parallel=0 ) override;

virtual void apply_to_inner( Matrix_real_float& parameters_mtx, const Matrix_real_float& precomputed_sincos, Matrix_float& input, int parallel=0 ) override;

/**
@brief Precision-agnostic apply entry point for float32/float64 execution.
@param parameters_mtx Precision-tagged parameter matrix carrier
@param input Precision-tagged matrix/state carrier
@param parallel Set 0 for sequential execution, 1 for OpenMP and 2 for TBB
*/
virtual void apply_to( Matrix_real_any& parameters_mtx, Matrix_any& input, int parallel=0 );




/**
@brief Call to apply the gate on the input array/matrix by input*CNOT
@param input The input array on which the gate is applied
*/
virtual void apply_from_right( Matrix_real& parameters_mtx, Matrix& input ) override;

virtual void apply_from_right_inner( Matrix_real& parameters_mtx, const Matrix_real& precomputed_sincos, Matrix& input ) override;

virtual void apply_from_right( Matrix_real_float& parameters_mtx, Matrix_float& input ) override;

virtual void apply_from_right_inner( Matrix_real_float& parameters_mtx, const Matrix_real_float& precomputed_sincos, Matrix_float& input ) override;


/**
@brief Call to evaluate the derivate of the circuit on an inout with respect to all of the free parameters.
@param parameters An array of the input parameters.
@param input The input array on which the gate is applied
@param parallel Set 0 for sequential execution, 1 for parallel execution with OpenMP (NOT IMPLEMENTED YET) and 2 for parallel with TBB (optional)
*/
virtual std::vector<Matrix> apply_derivate_to( Matrix_real& parameters_mtx, Matrix& input, int parallel ) override;

virtual void apply_derivate_to( Matrix_real& parameters_mtx, Matrix& input, int parallel, std::vector<Matrix>& output ) override;

void apply_derivate_to( Matrix_real& parameters_mtx, Matrix& input, int parallel, std::vector<Matrix>& output, size_t output_offset, bool resize_output );

virtual std::vector<Matrix_float> apply_derivate_to( Matrix_real_float& parameters_mtx, Matrix_float& input, int parallel ) override;

virtual void apply_derivate_to( Matrix_real_float& parameters_mtx, Matrix_float& input, int parallel, std::vector<Matrix_float>& output ) override;

void apply_derivate_to( Matrix_real_float& parameters_mtx, Matrix_float& input, int parallel, std::vector<Matrix_float>& output, size_t output_offset, bool resize_output );

virtual std::vector<Matrix> apply_to_combined( Matrix_real& parameters_mtx, Matrix& input, int parallel ) override;

virtual void apply_to_combined( Matrix_real& parameters_mtx, Matrix& input, int parallel, std::vector<Matrix>& output ) override;

virtual std::vector<Matrix> apply_to_combined_inner( Matrix_real& parameters_mtx, const Matrix_real& precomputed_sincos, Matrix& input, int parallel ) override;

virtual void apply_to_combined_inner( Matrix_real& parameters_mtx, const Matrix_real& precomputed_sincos, Matrix& input, int parallel, std::vector<Matrix>& output ) override;

virtual std::vector<Matrix_float> apply_to_combined( Matrix_real_float& parameters_mtx, Matrix_float& input, int parallel ) override;

virtual void apply_to_combined( Matrix_real_float& parameters_mtx, Matrix_float& input, int parallel, std::vector<Matrix_float>& output ) override;

virtual std::vector<Matrix_float> apply_to_combined_inner( Matrix_real_float& parameters_mtx, const Matrix_real_float& precomputed_sincos, Matrix_float& input, int parallel ) override;

virtual void apply_to_combined_inner( Matrix_real_float& parameters_mtx, const Matrix_real_float& precomputed_sincos, Matrix_float& input, int parallel, std::vector<Matrix_float>& output ) override;

/** Apply the block and return only the traces of its parameter derivatives. */
void apply_to_trace_derivatives( Matrix_real& parameters_mtx, Matrix& input, int parallel, Matrix& output, std::vector<QGD_Complex16>& traces );
void apply_to_trace_derivatives( Matrix_real_float& parameters_mtx, Matrix_float& input, int parallel, Matrix_float& output, std::vector<QGD_Complex16>& traces );

/**
@brief Append a U1 gate to the list of gates
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_u1(int target_qbit);

/**
@brief Add a U1 gate to the front of the list of gates
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_u1_to_front(int target_qbit);

/**
@brief Append a U2 gate to the list of gates
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_u2(int target_qbit);

/**
@brief Add a U2 gate to the front of the list of gates
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_u2_to_front(int target_qbit);

/**
@brief Append a U3 gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param Theta The Theta parameter of the U3 gate
@param Phi The Phi parameter of the U3 gate
@param Lambda The Lambda parameter of the U3 gate
*/
void add_u3(int target_qbit);

/**
@brief Add a U3 gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param Theta The Theta parameter of the U3 gate
@param Phi The Phi parameter of the U3 gate
@param Lambda The Lambda parameter of the U3 gate
*/
void add_u3_to_front(int target_qbit);

/**
@brief Append a RX gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_rx(int target_qbit);

/**
@brief Add a RX gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_rx_to_front(int target_qbit);

/**
@brief Append a RXX gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_rxx(std::vector<int> target_qbits);

/**
@brief Add a RXX gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_rxx_to_front(std::vector<int> target_qbits);

/**
@brief Append a RYY gate to the list of gates
@param target_qbits The identification numbers of the target qubits (should contain exactly 2 elements)
*/
void add_ryy(std::vector<int> target_qbits);

/**
@brief Add a RYY gate to the front of the list of gates
@param target_qbits The identification numbers of the target qubits (should contain exactly 2 elements)
*/
void add_ryy_to_front(std::vector<int> target_qbits);

/**
@brief Append a RZZ gate to the list of gates
@param target_qbits The identification numbers of the target qubits (should contain exactly 2 elements)
*/
void add_rzz(std::vector<int> target_qbits);

/**
@brief Add a RZZ gate to the front of the list of gates
@param target_qbits The identification numbers of the target qubits (should contain exactly 2 elements)
*/
void add_rzz_to_front(std::vector<int> target_qbits);
/**
@brief Append a R gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_r(int target_qbit);

/**
@brief Add a R gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_r_to_front(int target_qbit);

/**
@brief Append a RY gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_ry(int target_qbit);

/**
@brief Add a RY gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_ry_to_front(int target_qbit);

/**
@brief Append a Permutation gate to the list of gates
@param pattern The pattern of the permutation
*/
void add_permutation(const std::vector<int>& pattern);

/**
@brief Add a Permutation gate to the front of the list of gates
@param pattern The pattern of the permutation
*/
void add_permutation_to_front(const std::vector<int>& pattern);

/**
@brief Append a CRY gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cry(int target_qbit, int control_qbit);

/**
@brief Add a CRY gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cry_to_front(int target_qbit, int control_qbit);

/**
@brief Append a CRY gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_crx(int target_qbit, int control_qbit);

/**
@brief Add a CRY gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_crx_to_front(int target_qbit, int control_qbit);

/**
@brief Append a CRY gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_crz(int target_qbit, int control_qbit);

/**
@brief Add a CRY gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_crz_to_front(int target_qbit, int control_qbit);

/**
@brief Append a CRY gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cp(int target_qbit, int control_qbit);

/**
@brief Add a CRY gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cp_to_front(int target_qbit, int control_qbit);


/**
@brief Append a CR gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cr(int target_qbit, int control_qbit);

/**
@brief Add a CR gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cr_to_front(int target_qbit, int control_qbit);

/**
@brief Append a RZ gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_rz(int target_qbit);

/**
@brief Add a RZ gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_rz_to_front(int target_qbit);




/**
@brief Append a CNOT gate gate to the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cnot( int target_qbit, int control_qbit);



/**
@brief Add a C_NOT gate gate to the front of the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cnot_to_front( int target_qbit, int control_qbit );


/**
@brief Append a CROT gate gate to the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_crot( int target_qbit, int control_qbit);



/**
@brief Add a CROT gate gate to the front of the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_crot_to_front( int target_qbit, int control_qbit );

/**
@brief Append a CZ gate gate to the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cz( int target_qbit, int control_qbit);



/**
@brief Add a CZ gate gate to the front of the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cz_to_front( int target_qbit, int control_qbit );


/**
@brief Append a CH gate (i.e. controlled Hadamard gate) gate to the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_ch( int target_qbit, int control_qbit);



/**
@brief Add a CH gate (i.e. controlled Hadamard gate) gate to the front of the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_ch_to_front( int target_qbit, int control_qbit );

/**
@brief Append a CU gate (i.e. controlled U gate) gate to the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cu( int target_qbit, int control_qbit);



/**
@brief Add a CU gate (i.e. controlled U gate) gate to the front of the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_cu_to_front( int target_qbit, int control_qbit );

/**
@brief Append a CCX gate (i.e. Toffoli gate) to the list of gates
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbits Vector of control qubit indices (should contain exactly 2 elements for CCX)
*/
void add_ccx( int target_qbit, const std::vector<int>& control_qbits);

/**
@brief Add a CCX gate (i.e. Toffoli gate) to the front of the list of gates
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbits Vector of control qubit indices (should contain exactly 2 elements for CCX)
*/
void add_ccx_to_front( int target_qbit, const std::vector<int>& control_qbits );

/**
@brief Append a SWAP gate to the list of gates
@param target_qbits Vector of target qubit indices (should contain exactly 2 elements for SWAP)
*/
void add_swap( const std::vector<int>& target_qbits);

/**
@brief Add a SWAP gate to the front of the list of gates
@param target_qbits Vector of target qubit indices (should contain exactly 2 elements for SWAP)
*/
void add_swap_to_front( const std::vector<int>& target_qbits );

/**
@brief Append a CSWAP gate (Controlled SWAP) to the list of gates
@param target_qbits Vector of target qubit indices (should contain exactly 2 elements)
@param control_qbits Vector of control qubit indices (should contain exactly 1 element)
*/
void add_cswap( const std::vector<int>& target_qbits, const std::vector<int>& control_qbits);

/**
@brief Add a CSWAP gate (Controlled SWAP) to the front of the list of gates
@param target_qbits Vector of target qubit indices (should contain exactly 2 elements)
@param control_qbits Vector of control qubit indices (should contain exactly 1 element)
*/
void add_cswap_to_front( const std::vector<int>& target_qbits, const std::vector<int>& control_qbits );

/**
@brief Append a Hadamard gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_h(int target_qbit);

/**
@brief Add a Hadamard gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_h_to_front(int target_qbit);


/**
@brief Append a X gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_x(int target_qbit);

/**
@brief Add a X gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_x_to_front(int target_qbit);


/**
@brief Append a Y gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_y(int target_qbit);

/**
@brief Add a Y gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_y_to_front(int target_qbit);


/**
@brief Append a Z gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_z(int target_qbit);

/**
@brief Add a Z gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_z_to_front(int target_qbit);


/**
@brief Append a S gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_s(int target_qbit);

/**
@brief Add a S gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_s_to_front(int target_qbit);


/**
@brief Append a Sdg gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_sdg(int target_qbit);

/**
@brief Add a Sdg gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_sdg_to_front(int target_qbit);


/**
@brief Append a T gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_t(int target_qbit);

/**
@brief Add a T gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_t_to_front(int target_qbit);


/**
@brief Append a Tdg gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_tdg(int target_qbit);

/**
@brief Add a Tdg gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_tdg_to_front(int target_qbit);


/**
@brief Append a SX gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_sx(int target_qbit);

/**
@brief Add a SX gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_sx_to_front(int target_qbit);

/**
@brief Append a SXdg gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_sxdg(int target_qbit);

/**
@brief Add a SXdg gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_sxdg_to_front(int target_qbit);

/**
@brief Append a Sycamore gate (i.e. controlled Hadamard gate) gate to the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_syc( int target_qbit, int control_qbit);



/**
@brief Add a Sycamore gate (i.e. controlled Hadamard gate) gate to the front of the list of gates
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
@param target_qbit The identification number of the target qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_syc_to_front( int target_qbit, int control_qbit );




/**
@brief Append a Adaptive gate to the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_adaptive(int target_qbit, int control_qbit);

/**
@brief Add a Adaptive gate to the front of the list of gates
@param target_qbit The identification number of the targt qubit. (0 <= target_qbit <= qbit_num-1)
@param control_qbit The identification number of the control qubit. (0 <= target_qbit <= qbit_num-1)
*/
void add_adaptive_to_front(int target_qbit, int control_qbit);


/**
@brief Append a list of gates to the list of gates
@param gates_in A list of gate class instances.
*/
void add_gates( std::vector<Gate*> gates_in );


/**
@brief Add an array of gates to the front of the list of gates
@param gates_in A list of gate class instances.
*/
void add_gates_to_front( std::vector<Gate*> gates_in );


/**
@brief Append a general gate to the list of gates
@param gate A pointer to a class Gate describing an gate.
*/
void add_gate( Gate* gate );

/**
@brief Append a GENERAL_OPERATION gate with an explicitly provided matrix.
@param operation_mtx The operation matrix. Must be matrix_size x matrix_size.
@param target_qbits Optional metadata for target qubits involved in this gate.
@param control_qbits Optional metadata for control qubits involved in this gate.
*/
void add_general_operation(
    const Matrix& operation_mtx,
    const std::vector<int>& target_qbits = std::vector<int>(),
    const std::vector<int>& control_qbits = std::vector<int>()
);

/**
@brief Add an gate to the front of the list of gates
@param gate A pointer to a class Gate describing an gate.
*/
void add_gate_to_front( Gate* gate );


/**
@brief Call to insert a gate at a given position 
@param gate A pointer to a class Gate describing a gate.
@param idx The position where to insert the gate.
*/
void insert_gate( Gate* gate, int idx );


/**
@brief Call to add the number of the individual gate types in the circuit to the map given in the argument
@param A map<gate_name, gate_count> describing the number of the individual gate types
*/
void add_gate_nums( std::map<std::string, int>& gate_nums );


/**
@brief Call to get the number of the individual gate types in the list of gates
@return Returns with a map<gate_name, gate_count> describing the number of the individual gate types
*/
std::map<std::string, int> get_gate_nums();


/**
@brief Call to get the number of free parameters
@return Return with the number of parameters of the gates grouped in the gate block.
*/
int get_parameter_num() override;



/**
@brief Call to get the number of gates grouped in the class
@return Return with the number of the gates grouped in the gate block.
*/
int get_gate_num();


/**
@brief Call to print the list of gates stored in the block of gates for a specific set of parameters
@param parameters The parameters of the gates that should be printed.
@param start_index The ordinal number of the first gate.
*/
void list_gates( const Matrix_real &parameters, int start_index );


/**
@brief Call to create a new circuit with remapped qubits
@param qbit_map The map to reorder the qbits in a form of map: {int(initial_qbit): int(remapped_qbit)}.
@return Returns with the remapped circuit
*/
Gates_block* create_remapped_circuit( const std::map<int, int>& qbit_map );


/**
@brief Call to create a new circuit with remapped qubits
@param qbit_map The map to reorder the qbits in a form of map: {int(initial_qbit): int(remapped_qbit)}. . 
@param qbit_num The number of qubits in the remapped circuit
@return Returns with the remapped circuit
*/
Gates_block* create_remapped_circuit( const std::map<int, int>& qbit_map, const int qbit_num_ );


/**
@brief Call to reorder the qubits in the matrix of the gates (Obsolete function)
@param qbit_list The reordered list of qubits spanning the matrix
*/
virtual void reorder_qubits( std::vector<int> qbit_list ) override;


/**
@brief Call to get the qubits involved in the gates stored in the block of gates.
@return Return with a list of the involved qubits
*/
std::vector<int> get_involved_qubits(bool only_target=false) override;

/**
@brief Call to get the gates stored in the class.
@return Return with a list of the gates.
*/
std::vector<Gate*> get_gates();


/**
@brief Call to get the gates stored in the class.
@return Return with a list of the gates.
*/
Gate* get_gate(int idx);

/**
@brief Call to append the gates of an gate block to the current block
@param op_block A pointer to an instance of class Gate_block
*/
void combine(Gates_block* op_block);



void set_min_fusion( int min_fusion );

/**
@brief Set the number of qubits spanning the matrix of the gates stored in the block of gates.
@param qbit_num_in The number of qubits spanning the matrices.
*/
virtual void set_qbit_num( int qbit_num_in ) override;


/**
@brief Create a clone of the present class.
@return Return with a pointer pointing to the cloned object.
*/
virtual Gates_block* clone() override;

/**
@brief Call to extract the gates stored in the class.
@param op_block An instance of Gates_block class in which the gates will be stored. (The current gates will be erased)
@return Return with 0 on success.
*/
int extract_gates( Gates_block* op_block );



/**
@brief Call to determine, whether the circuit contains daptive gate or not.
@return Return with true if the circuit contains an adaptive gate.
*/
bool contains_adaptive_gate();

/**
@brief Call to determine, whether the sub-circuit at a given position in the circuit contains daptive gate or not.
@param idx The position of the gate to be checked.
@return Return with true if the circuit contains an adaptive gate.
*/
bool contains_adaptive_gate(int idx);



/**
@brief Call to evaluate the reduced densiy matrix.
@param parameters An array of parameters to calculate the entropy
@param input_state The input state on which the gate structure is applied
@param qbit_list Subset of qubits for which the entropy should be calculated. (Should conatin unique elements)
@Return Returns with the reduced density matrix.
*/
Matrix get_reduced_density_matrix( Matrix_real& parameters_mtx, Matrix& input_state, matrix_base<int>& qbit_list_subset );



/**
@brief Call to evaluate the seconf Rényi entropy. The quantum circuit is applied on an input state input. The entropy is evaluated for the transformed state.
@param parameters An array of parameters to calculate the entropy
@param input_state The input state on which the gate structure is applied
@param qbit_list Subset of qubits for which the entropy should be calculated. (Should conatin unique elements)
@Return Returns with the calculated entropy
*/
double get_second_Renyi_entropy( Matrix_real& parameters_mtx, Matrix& input_state, matrix_base<int>& qbit_list );



/**
@brief Call to obtain the parent gates in the circuit. A parent gate needs to be applied prior to the given gate. The parent gates are stored via the "parents" attribute of the gate instance
@param gate The gate for which the parents are determined. 
*/
void determine_parents( Gate* gate );


/**
@brief Call to obtain the child gates in the circuit. A child gate needs to be applied after the given gate. The children gates are stored via the "children" attribute of the gate instance
@param gate The gate for which the children are determined. 
*/
void determine_children( Gate* gate );



//////// experimental attributes to partition the circuits into subsegments. Advantageous in simulation of larger circuits ///////////űű

void fragment_circuit();
void get_parameter_max(Matrix_real &range_max);

//////// experimental attributes to partition the circuits into subsegments. Advantageous in simulation of larger circuits ///////////űű

#ifdef __DFE__

/**
@brief Call to convert gate data (and derivate gate data) to DFE data structure
@return 
*/
DFEgate_kernel_type* convert_to_DFE_gates_with_derivates( Matrix_real& parameters_mtx, int& gatesNum, int& gateSetNum, int& redundantGateSets, bool only_derivates=false );

/**
@brief Call to adjust DFE gate paremeters to evaluate the derivates
@return 
*/
void adjust_parameters_for_derivation( DFEgate_kernel_type* DFEgates, const int  gatesNum, int& gate_idx, int& gate_set_index );

/**
@brief Call to convert gate data to batched DFE data structure
@return 
*/
DFEgate_kernel_type* convert_to_batched_DFE_gates( std::vector<Matrix_real>& parameters_mtx_vec, int& gatesNum, int& gateSetNum, int& redundantGateSets );



/**
@brief Call to convert gate data to DFE data structure
@return 
*/
DFEgate_kernel_type* convert_to_DFE_gates( Matrix_real& parameters_mtx, int& gatesNum );

/**
@brief Call to convert gate data to DFE data structure
@return 
*/
void convert_to_DFE_gates( const Matrix_real& parameters_mtx, DFEgate_kernel_type* DFEgates, int& start_index );

#endif


#ifdef __GROQ__

void extract_gate_kernels_target_and_control_qubits(std::vector<Matrix> &u3_qbit, std::vector<int> &target_qbit, std::vector<int> &control_qbit, Matrix_real& parameters_mtx);

#endif


/**
@brief Method to reset the parameter start indices of gate operations incorporated in the circuit. (When a gate is inserted into the circuit at other position than the end.)
*/
void reset_parameter_start_indices();



/**
@brief Method to reset the dependency graph of the gates in the circuit
*/
void reset_dependency_graph();


/**
@brief Method to generate a flat circuit. A flat circuit is a circuit does not containing subcircuits: there are no Gates_block instances (containing subcircuits) in the resulting circuit. If the original circuit contains subcircuits, the gates in the subcircuits are directly incorporated in the resulting flat circuit.
*/
Gates_block* get_flat_circuit();


/**
@brief Call to extract parameters from the parameter array corresponding to the circuit, in which the gate is embedded.
@param parameters The parameter array corresponding to the circuit in which the gate is embedded
@return Returns with the array of the extracted parameters.
*/
virtual Matrix_real extract_parameters( Matrix_real& parameters ) override;

};



/**
@brief ?????????
@return Return with ?????????
*/
void export_gate_list_to_binary(Matrix_real& parameters, Gates_block* gates_block, const std::string& filename, int verbosity=3);

/**
@brief ?????????
@return Return with ?????????
*/
void export_gate_list_to_binary(Matrix_real& parameters, Gates_block* gates_block, FILE* pFile, int verbosity=3);


/**
@brief ?????????
@return Return with ?????????
*/
Gates_block* import_gate_list_from_binary(Matrix_real& parameters, const std::string& filename, int verbosity=3);


/**
@brief ?????????
@return Return with ?????????
*/
Gates_block* import_gate_list_from_binary(Matrix_real& parameters, FILE* pFile, int verbosity=3);

//////// experimental attributes to partition the circuits into subsegments. Advantageous in simulation of larger circuits ///////////
bool is_qbit_present(std::vector<int> involved_qbits, int new_qbit, int num_of_qbits);
//////// experimental attributes to partition the circuits into subsegments. Advantageous in simulation of larger circuits ///////////



/**
@brief Call to reverse the order of the parameters in an array
@param v_in The real input vector.
@param gates The associated list of gates. (does not get reversed)
@return Return with the reversed array
*/
Matrix_real reverse_parameters( const Matrix_real& v_in, std::vector<Gate*>::iterator gates_it, int num_of_gates );


/**
@brief Call to inverse-reverse the order of the parameters in an array
@param v_in The real input vector.
@param gates The associated list of gates. (does not get reversed)
@return Return with the reversed array
*/
Matrix_real inverse_reverse_parameters( const Matrix_real& v_in, std::vector<Gate*>::iterator gates_it, int num_of_gates );

#endif //GATES_BLOCK,
