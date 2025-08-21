#include "operators/matmul.h"

namespace infini
{

    MatmulObj::MatmulObj(GraphObj *graph, Tensor A, Tensor B, Tensor C, bool transA,
                         bool transB)
        : OperatorObj(OpType::MatMul, TensorVec{A, B}, {C}),
          transA(transA), transB(transB)
    {
        IT_ASSERT(checkValid(graph));
    }

    string MatmulObj::toString() const
    {
        std::ostringstream os;
        os << "Matmul([" << (transA ? "A^T" : "A") << "," << (transB ? "B^T" : "B]")
           << ",A=" << inputs[0]->getGuid()
           << ",B=" << inputs[1]->getGuid() << ",C=" << outputs[0]->getGuid()
           << ",mnk=[" << m << "," << n << "," << k << "])";
        return os.str();
    }

    optional<vector<Shape>> MatmulObj::inferShape(const TensorVec &inputs)
    {
        // =================================== 作业 ===================================
        // TODO：返回经过 matmul 操作后的 shape
        // REF: https://github.com/onnx/onnx/blob/main/docs/Operators.md#gemm
        // =================================== 作业 ===================================
        Tensor A = inputs[0];
        Tensor B = inputs[1];

        int rankA = A->getRank();
        int rankB = B->getRank();

        _IT_ASSERT_2(rankA>=2 || rankB>=2,"The input tensor dimension for matrix multiplication should be at least 2 dimensions");

        Shape outputshape(rankA);
        for(int i=0;i<rankA-2;++i){
            int dimA = A->getDims()[i];
            int dimB = B->getDims()[i];
            _IT_ASSERT_2((dimA == dimB || dimA == 1 || dimB == 1), "Dimension does not meet broadcast requirements");
            outputshape[i] = std::max(dimA, dimB);
        }

        // 获取乘法操作时A的行、列
        int A_M = transA?A->getDims()[rankA-1]:A->getDims()[rankA-2];
        int A_N = transA?A->getDims()[rankA-2]:A->getDims()[rankA-1];
        // 获取乘法操作时B的行、列
        int B_M = transB?B->getDims()[rankA-1]:B->getDims()[rankA-2];
        int B_N = transB?B->getDims()[rankA-2]:B->getDims()[rankA-1];

        _IT_ASSERT_2(A_N == B_M, "Matrix multiplication dimension does not match");

        outputshape[rankA - 2] = A_M;
        outputshape[rankA - 1] = B_N;

        return std::vector<Shape>{outputshape};
    }

} // namespace infini