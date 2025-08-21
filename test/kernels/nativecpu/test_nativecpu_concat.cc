#include "core/graph.h"
#include "core/runtime.h"
#include "operators/concat.h"

#include "test.h"

namespace infini {

TEST(Concat, NativeCpu) {
    Runtime runtime = NativeCpuRuntimeObj::getInstance();
    Graph g = make_ref<GraphObj>(runtime);

    auto t1 = g->addTensor({2, 2, 3, 1}, DataType::Float32);
    auto t2 = g->addTensor({2, 2, 1, 1}, DataType::Float32);
    auto t3 = g->addTensor({2, 2, 2, 1}, DataType::Float32);
    auto op = g->addOp<ConcatObj>(TensorVec{t1, t2, t3}, nullptr, 2);
    g->dataMalloc();
    std::cout << "Tensor sizes: " 
              << "t1=" << t1->getBytes() << " bytes, "
              << "t2=" << t2->getBytes() << " bytes, "
              << "t3=" << t3->getBytes() << " bytes" << std::endl;
    t1->setData(IncrementalGenerator());
    t2->setData(OneGenerator());
    t3->setData(OneGenerator());
    // 调试：检查输入数据
    std::cout << "Input data check:" << std::endl;
    t1->printData();
    t2->printData(); 
    t3->printData();

    runtime->run(g);
     std::cout << "Output data:" << std::endl;
    op->getOutput()->printData();
    std::cout << "testing" << std::endl;
    EXPECT_TRUE(op->getOutput()->equalData(
        vector<float>{0, 1, 2, 1, 1, 1, 3, 4,  5,  1, 1, 1,
                      6, 7, 8, 1, 1, 1, 9, 10, 11, 1, 1, 1}));
    std::cout << "tested" << std::endl;
}

} // namespace infini
