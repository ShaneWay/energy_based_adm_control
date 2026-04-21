#ifndef BASE_PARAM_H
#define BASE_PARAM_H

#include <Eigen/Dense>
#include <string>
#include <iostream>
#include <filesystem>
#include <vector>
#include <yaml-cpp/yaml.h>

class BaseParam {
public:
    double dt;
    double run_time;
    std::string urdf_path; // Path to the robot URDF file
    std::string ee_frame_name;
    
    // ================== Meta Parameters ==================
    std::string config_name;

    // ================== Dimensions ==================
    int num_dof;     // Number of degrees of freedom of the robot joints (e.g., 7)
    int task_dof;    // Number of degrees of freedom of the task space (e.g., 6 for SE3)

    // ================== Hardware and Task Parameters ==================
    Eigen::MatrixXd M;       // Joint space mass/inertia matrix (num_dof x num_dof)
    Eigen::MatrixXd K_T;     // Cartesian space stiffness matrix (task_dof x task_dof)
    Eigen::MatrixXd B_T;     // Cartesian space damping matrix (task_dof x task_dof)

    // ================== Energy Tank Parameters ==================
    double E_total_max;    // Maximum allowed total energy of the system (\bar{E}_{total})
    double P_motion_max;   // Maximum allowed robot motion power (\bar{P}_{motion})
    double E_tank_max;     // Upper limit of tank energy (\bar{E}_{tank})
    double E_tank_min;     // Lower limit of tank energy (\underline{E}_{tank})
    double P_tank_min;     // Maximum negative power allowed to be extracted to the tank (\underline{P}_{tank})
    double E_tank_initial; // Initial energy of the tank

    double traj_duration;

    Eigen::VectorXd target_x;

    // Default constructor: fully strictly aligned with the paper's Table I
    BaseParam() : 
        dt(0.001),            // Default control period 1ms
        run_time(10.0),       // Default run time
        num_dof(7),           // Default to 7-DOF
        task_dof(6),          // Default to 6-DOF task space (Cartesian Impedance)
        E_total_max(1.5),     // Table I: Robot Energy Limit
        P_motion_max(0.3),    // Table I: Max Robot Power
        E_tank_max(5.5),      // Table I: Max Energy tank limit
        E_tank_min(0.5),      // Table I: Min Energy tank limit
        P_tank_min(-0.5),     // Table I: Max Task 1 Power Limit
        E_tank_initial(5.0),  // Table I: Initial Energy tank
        traj_duration(3.0),
        ee_frame_name("EndEffector_Link")
    {
        M = Eigen::MatrixXd::Identity(num_dof, num_dof); 
        
        // Table I: Cartesian stiffness (Translation: 900, Rotation: 40)
        K_T = Eigen::MatrixXd::Identity(task_dof, task_dof);
        K_T.block<3,3>(0,0) *= 900.0; 
        K_T.block<3,3>(3,3) *= 40.0;  
        
        // Table I: Cartesian damping (Translation: 5, Rotation: 5)
        B_T = Eigen::MatrixXd::Identity(task_dof, task_dof) * 5.0; 
        
        target_x = Eigen::VectorXd::Zero(task_dof);
    }

    // Core interface: Load parameters from YAML file
    bool loadFromYaml(const std::string& filepath) {
        try {
            YAML::Node config = YAML::LoadFile(filepath);
            std::string actual_filepath = filepath;

            // 1. Handle nested configuration files
            if (config["selected_config"]) {
                std::string sub_config = config["selected_config"].as<std::string>();
                std::filesystem::path master_path(filepath);
                
                actual_filepath = (master_path.parent_path() / sub_config).string();
                config_name = std::filesystem::path(sub_config).stem().string(); 
                
                config = YAML::LoadFile(actual_filepath);
                std::cout << "[INFO] Nested config detected. Loading sub-config: " << actual_filepath << "\n";
            } else {
                config_name = std::filesystem::path(filepath).stem().string();
            }

            // ==========================================
            // Read dimensions first to initialize matrices
            // ==========================================
            if (config["num_dof"]) {
                num_dof = config["num_dof"].as<int>();
                M = Eigen::MatrixXd::Identity(num_dof, num_dof);
            } else {
                std::cout << "[INFO] 'num_dof' not found. Using default: " << num_dof << "\n";
            }

            if (config["task_dof"]) {
                task_dof = config["task_dof"].as<int>();
                // Safe initialization before loading custom YAML matrices
                K_T = Eigen::MatrixXd::Identity(task_dof, task_dof) * 100.0;
                B_T = Eigen::MatrixXd::Identity(task_dof, task_dof) * 5.0; 
                target_x = Eigen::VectorXd::Zero(task_dof);
            } else {
                std::cout << "[INFO] 'task_dof' not found. Using default: " << task_dof << "\n";
            }

            // ==========================================
            // Load standard parameters
            // ==========================================
            if (config["dt"]) dt = config["dt"].as<double>();
            if (config["run_time"]) run_time = config["run_time"].as<double>();
            if (config["urdf_path"]) urdf_path = config["urdf_path"].as<std::string>();
            if (config["traj_duration"]) traj_duration = config["traj_duration"].as<double>();
            if (config["ee_frame_name"]) {
                ee_frame_name = config["ee_frame_name"].as<std::string>();
            } else {
                std::cout << "[INFO] 'ee_frame_name' not found. Using default: " << ee_frame_name << "\n";
            }
            // ==========================================
            // Read Target Position Vector
            // ==========================================
            if (config["target_x"]) {
                std::vector<double> pos = config["target_x"].as<std::vector<double>>();
                if (pos.size() == task_dof) {
                    for (int i = 0; i < task_dof; ++i) target_x(i) = pos[i];
                } else {
                    std::cerr << "[Warning] target_x size mismatch! Expected " << task_dof << " elements.\n";
                }
            }

            // ==========================================
            // Read inertia matrix M (num_dof x num_dof)
            // ==========================================
            if (config["M_matrix"]) {
                std::vector<double> m_vec = config["M_matrix"].as<std::vector<double>>();
                if (m_vec.size() == num_dof * num_dof) {
                    for (int i = 0; i < num_dof; ++i) {
                        for (int j = 0; j < num_dof; ++j) {
                            M(i, j) = m_vec[i * num_dof + j];
                        }
                    }
                } else {
                    std::cerr << "[Warning] M_matrix must have exactly " << (num_dof * num_dof) << " elements! Using default.\n";
                }
            }

            // ==========================================
            // Read Cartesian stiffness matrix K_T (task_dof x task_dof)
            // ==========================================
            if (config["K_T_matrix"]) {
                std::vector<double> k_vec = config["K_T_matrix"].as<std::vector<double>>();
                if (k_vec.size() == task_dof * task_dof) {
                    for (int i = 0; i < task_dof; ++i) {
                        for (int j = 0; j < task_dof; ++j) {
                            K_T(i, j) = k_vec[i * task_dof + j];
                        }
                    }
                } else {
                    std::cerr << "[Warning] K_T_matrix must have exactly " << (task_dof * task_dof) << " elements! Using default.\n";
                }
            }

            // ==========================================
            // Read Cartesian damping matrix B_T (task_dof x task_dof)
            // [CRITICAL FIX]: Iterating using task_dof, NOT num_dof
            // ==========================================
            if (config["B_T_matrix"]) {
                std::vector<double> b_vec = config["B_T_matrix"].as<std::vector<double>>();
                if (b_vec.size() == task_dof * task_dof) {
                    for (int i = 0; i < task_dof; ++i) {
                        for (int j = 0; j < task_dof; ++j) {
                            B_T(i, j) = b_vec[i * task_dof + j];
                        }
                    }
                } else {
                    std::cerr << "[Warning] B_T_matrix must have exactly " << (task_dof * task_dof) << " elements! Using default.\n";
                }
            } else {
                std::cout << "[INFO] 'B_T_matrix' not found in YAML. Using default.\n";
            }

            // ==========================================
            // Parse energy_tank parameter group
            // ==========================================
            if (config["energy_tank"]) {
                YAML::Node params = config["energy_tank"];

                if (params["E_total_max"]) E_total_max = params["E_total_max"].as<double>();
                if (params["P_motion_max"]) P_motion_max = params["P_motion_max"].as<double>();
                if (params["E_tank_max"]) E_tank_max = params["E_tank_max"].as<double>();
                if (params["E_tank_min"]) E_tank_min = params["E_tank_min"].as<double>();
                if (params["P_tank_min"]) P_tank_min = params["P_tank_min"].as<double>();
                if (params["E_tank_initial"]) E_tank_initial = params["E_tank_initial"].as<double>();
            } else {
                std::cerr << "[Warning] 'energy_tank' node not found in YAML. Using default values.\n";
            }

            return true;

        } catch (const YAML::Exception& e) {
            std::cerr << "[Error] YAML Loading Error in BaseParam: " << e.what() << "\n";
            std::cerr << "[INFO] Falling back to default parameters.\n";
            return false; 
        }
    }
};

#endif // BASE_PARAM_H