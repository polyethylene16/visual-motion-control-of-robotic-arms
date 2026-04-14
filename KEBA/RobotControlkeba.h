
#ifndef __myprj_H_
#define __myprj_H_

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct {
	double X, Y, Z, roll, pitch, yaw;  // XYZŷ���� (Roll-Pitch-Yaw)
} EulerAngles2;

typedef struct {
	double J0, J1, J2, J3, J4, J5;  // XYZŷ���� (Roll-Pitch-Yaw)
} JntAngle;


#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
	double x, y, z;
} Vector3D;


typedef struct {
	double yaw;     /*!<ƫ���� (��Z��)*/
	double pitch;   /*!<������ (��Y��)*/
	double roll;    /*!<��ת�� (��X��)*/
} EulerAngles;


typedef struct {
	double data[3][3];
} Matrix3x3;



#define EPSILON 1e-12
#define TWO_PI (2.0 * M_PI)

void matrixMultiply4x4_optimized(const double A[4][4], const double B[4][4], double C[4][4]);
double max(double x, double y);
int abs(int x);
double abs2(double* x);


//1.关节角-》齐次变换矩阵
void TrasMatrix_SingleCal_SDH(double targetTM[4][4], double jntPos[6]);
//2.齐次变换矩阵-》ZYX笛卡尔位姿
EulerAngles2 rotationMatrixToEulerXYZ(double T_next[4][4]);
//3.笛卡尔位姿-》齐次变换矩阵
void pose_to_transform(double x, double y, double z,
	double roll, double pitch, double yaw,
	double T[4][4]);
//4.齐次变换矩阵求逆解-》关节角
void ikine_simplify(double T_goat[4][4], double itheta[8][6], double T06[4][4],  double* S5);
void choose_theta(double itheta[8][6], double itheta_last[6], double itheta_now[6]);

EulerAngles2 JnttoZYX(double J0,double J1,double J2,double J3,double J4,double J5);
JntAngle ZYXtoJntAngle(EulerAngles2 ZYXpose , JntAngle jntangle_now);


#ifdef __cplusplus
}
#endif

#endif /* __myprj_H_ */
