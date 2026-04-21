#ifndef MATH_PRE_H
#define MATH_PRE_H

#include <Eigen/Dense>
#include <cmath>
#include <Eigen/SVD>
#include <vector>
#include <algorithm>
#include <limits>

// Include Pinocchio core algorithm headers
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>

class MathPre {
public:
    /**
     * @brief Generalized N-DOF kinematics solver using Pinocchio.
     * Automatically computes forward kinematics, velocity, and task Jacobian.
     * * @param model    Pinocchio model
     * @param data     Pinocchio data cache
     * @param q        Input joint angles (N-DOF)
     * @param dq       Input joint velocities (N-DOF)
     * @param frame_id Target end-effector Frame ID
     * @param task_dof Degrees of freedom of the task space (e.g., 3 for XYZ, 6 for SE(3))
     * @param out_pose  [out] Actual end-effector SE3 pose (Position + Orientation)
     * @param out_twist [out] Actual end-effector spatial velocity (Linear + Angular)
     * @param out_J     [out] Task Jacobian matrix
     */
    static inline void updateKinematics(
        const pinocchio::Model& model, 
        pinocchio::Data& data, 
        const Eigen::VectorXd& q, 
        const Eigen::VectorXd& dq, 
        int frame_id,
        int task_dof,
        pinocchio::SE3& out_pose, 
        Eigen::VectorXd& out_twist, 
        Eigen::MatrixXd& out_J) 
    {
        pinocchio::forwardKinematics(model, data, q, dq);
        pinocchio::updateFramePlacements(model, data);

        // 1. Extract full SE3 pose
        out_pose = data.oMf[frame_id];

        // 2. Extract spatial velocity (Twist) in LOCAL_WORLD_ALIGNED frame
        pinocchio::Motion v_ee = pinocchio::getFrameVelocity(model, data, frame_id, pinocchio::LOCAL_WORLD_ALIGNED);
        out_twist = v_ee.toVector().head(task_dof);

        // 3. Compute and crop Jacobian
        Eigen::MatrixXd J_full = Eigen::MatrixXd::Zero(6, model.nv);
        pinocchio::computeFrameJacobian(model, data, q, frame_id, pinocchio::LOCAL_WORLD_ALIGNED, J_full);
        out_J = J_full.topRows(task_dof); 
    }

    /**
     * @brief Compute the Augmented Jacobian by vertically stacking multiple task Jacobians.
     */
    static inline Eigen::MatrixXd computeAugmentedJacobian(const std::vector<Eigen::MatrixXd>& J_list) {
        if (J_list.empty()) {
            // Return an empty matrix if the list is empty
            return Eigen::MatrixXd(0, 0); 
        }

        // 1. Calculate total rows. The number of columns must be the same for all Jacobian matrices (robot's DOF)
        int total_rows = 0;
        int cols = J_list[0].cols();
        for (const auto& J : J_list) {
            total_rows += J.rows();
        }

        // 2. Initialize an all-zero augmented Jacobian matrix
        Eigen::MatrixXd J_bar = Eigen::MatrixXd::Zero(total_rows, cols);

        // 3. Iterate through the list and vertically concatenate the matrices using the block operation
        int current_row = 0;
        for (const auto& J : J_list) {
            J_bar.block(current_row, 0, J.rows(), cols) = J;
            current_row += J.rows();
        }

        return J_bar;
    }

    /**
     * @brief Compute the Moore-Penrose pseudo-inverse of a matrix (using SVD).
     */
    static inline Eigen::MatrixXd pseudoInverse(const Eigen::MatrixXd& a, double epsilon = std::numeric_limits<double>::epsilon()) {
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
        double tolerance = epsilon * std::max(a.cols(), a.rows()) * svd.singularValues().array().abs()(0);
        
        Eigen::MatrixXd a_pinv = Eigen::MatrixXd::Zero(a.cols(), a.rows());
        for (int i = 0; i < svd.singularValues().size(); ++i) {
            if (svd.singularValues()(i) > tolerance) {
                a_pinv(i, i) = 1.0 / svd.singularValues()(i);
            }
        }
        return svd.matrixV() * a_pinv * svd.matrixU().adjoint();
    }

    /**
     * @brief Compute the Dynamically Consistent Pseudo-inverse.
     * Formula: J_M^+ = M^{-1} J^T (J M^{-1} J^T)^+
     * * @param J Task Jacobian matrix
     * @param M Robot's Inertia Matrix
     */
    static inline Eigen::MatrixXd computeDynConsistentPseudoInverse(const Eigen::MatrixXd& J, const Eigen::MatrixXd& M) {
        Eigen::MatrixXd M_inv = M.inverse();
        Eigen::MatrixXd Lambda_inv = J * M_inv * J.transpose();
        
        // Use SVD to compute the pseudo-inverse of Lambda_inv to handle singularities
        Eigen::MatrixXd Lambda = pseudoInverse(Lambda_inv, 1e-4); 
        
        return M_inv * J.transpose() * Lambda;
    }

    /**
     * @brief Compute the Null Space Projection Matrix N(q).
     * Eq (5) from paper: N_i(q) = I - J^T (J^{M+})^T
     * * @param J Augmented Jacobian matrix of tasks with higher priority
     * @param M Robot's Inertia Matrix
     */
    static inline Eigen::MatrixXd computeNullSpaceProjection(const Eigen::MatrixXd& J, const Eigen::MatrixXd& M) {
        int n = M.rows(); // Robot joint DOFs
        Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n, n);
        
        // If it is the primary task (i=1), the paper states its null space projection matrix is the identity matrix
        if (J.rows() == 0 || J.isZero(1e-6)) {
            return I;
        }

        // 1. Compute the dynamically consistent pseudo-inverse
        Eigen::MatrixXd J_dyn_pinv = computeDynConsistentPseudoInverse(J, M);
        
        // 2. Compute the null space projection matrix: N = I - J^T * (J_M^+)^T
        return I - J.transpose() * J_dyn_pinv.transpose();
    }

    /**
     * @brief Compute the Jacobian matrix for a joint space task.
     * * @param num_dof      Total DOFs of the robot (e.g., 7 for Panda)
     * @param target_joint Index of the target joint (0-based, e.g., the 3rd joint is 2)
     * @return Eigen::MatrixXd 1xN task Jacobian matrix
     */
    static inline Eigen::MatrixXd computeJointTaskJacobian(
        int num_dof, 
        int target_joint) 
    {
        // The DOF of a joint task is usually 1, so the Jacobian matrix size is 1 x N
        Eigen::MatrixXd J_joint = Eigen::MatrixXd::Zero(1, num_dof);
        
        // Only the column corresponding to the target joint is 1, the rest are 0. 
        // This means the task velocity (dx) is exactly equal to the target joint velocity (dq).
        if (target_joint >= 0 && target_joint < num_dof) {
            J_joint(0, target_joint) = 1.0;
        }
        
        return J_joint;
    }

    /**
     * @brief Compute the Jacobian matrix for a Cartesian space task.
     * * @param model    Pinocchio model
     * @param data     Pinocchio data
     * @param q        Current joint angles of the robot
     * @param frame_id Target Frame ID (e.g., end-effector)
     * @param task_dof Task DOF (e.g., 3 for XYZ position, 6 for position + orientation)
     * @return Eigen::MatrixXd Cropped task Jacobian matrix
     */
    static inline Eigen::MatrixXd computeCartesianTaskJacobian(
        const pinocchio::Model& model,
        pinocchio::Data& data,
        const Eigen::VectorXd& q,
        int frame_id,
        int task_dof = 6) 
    {
        // 1. Initialize a 6xN full-rank Jacobian matrix (N is the robot DOF model.nv)
        Eigen::MatrixXd J_full = Eigen::MatrixXd::Zero(6, model.nv);

        // 2. Compute the Jacobian matrix for the specified Frame. 
        // Using LOCAL_WORLD_ALIGNED makes the translation part directly correspond to X/Y/Z velocities in the world frame.
        pinocchio::computeFrameJacobian(model, data, q, frame_id, pinocchio::LOCAL_WORLD_ALIGNED, J_full);

        // 3. Crop based on the specific task DOF. 
        // If it's a 3-DOF pure position control, extract the first 3 rows. 
        // If it's a full 6-DOF impedance control, return all 6 rows.
        return J_full.topRows(task_dof);
    }
};

#endif // MATH_PRE_H