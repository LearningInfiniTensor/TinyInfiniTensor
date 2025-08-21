#include "core/graph.h"
#include "operators/matmul.h"
#include "operators/transpose.h"
#include <algorithm>
#include <numeric>
#include <queue>

namespace infini
{

    void GraphObj::addOperatorAndConnect(const Operator &op)
    {
        sorted = false;
        ops.push_back(op);
        for (auto &input : op->getInputs())
        {
            if (input)
            {
                input->addTarget(op);
                if (auto pred = input->getSource())
                {
                    pred->addSuccessors(op);
                    op->addPredecessors(pred);
                }
            }
        }
        for (auto &output : op->getOutputs())
        {
            if (output)
            {
                output->setSource(op);
                for (auto &succ : output->getTargets())
                {
                    succ->addPredecessors(op);
                    op->addSuccessors(succ);
                }
            }
        }
    }

    string GraphObj::toString() const
    {
        std::cout << "Call toString\n";
        std::ostringstream oss;
        oss << "Graph Tensors:\n";
        for (const auto &tensor : tensors)
            oss << tensor << "\n";

        oss << "Graph operators:\n";
        for (const auto &op : ops)
        {
            vector<UidBaseType> preds, succs;
            for (auto &o : op->getPredecessors())
                preds.emplace_back(o->getGuid());
            for (auto &o : op->getSuccessors())
                succs.emplace_back(o->getGuid());
            oss << "OP " << op->getGuid();
            oss << ", pred " << vecToString(preds);
            oss << ", succ " << vecToString(succs);
            oss << ", " << op << "\n";
        }
        std::cout << "end\n";
        return oss.str();
    }

    bool GraphObj::topo_sort()
    {
        if (this->sorted)
        {
            return true;
        }
        std::vector<Operator> sorted;
        std::unordered_set<OperatorObj *> flags;
        sorted.reserve(ops.size());
        flags.reserve(ops.size());
        while (sorted.size() < ops.size())
        {
            // Any node is move to sorted in this loop.
            auto modified = false;
            for (auto const &op : ops)
            {
                if (auto const &inputs = op->getInputs();
                    flags.find(op.get()) == flags.end() &&
                    std::all_of(inputs.begin(), inputs.end(),
                                [&flags](auto const &input)
                                {
                                    auto ptr = input->getSource().get();
                                    return !ptr || flags.find(ptr) != flags.end();
                                }))
                {
                    modified = true;
                    sorted.emplace_back(op);
                    flags.insert(op.get());
                }
            }
            if (!modified)
            {
                return false;
            }
        }
        this->ops = std::move(sorted);
        return this->sorted = true;
    }

    void GraphObj::optimize()
    {
        // =================================== 作业 ===================================
        // TODO: 设计一个算法来实现指定的图优化规则
        // 图优化规则如下：
        // 1. 去除冗余的算子（例如，两个相邻的算子都是 transpose 算子，且做的是相反的操作，可以将其全部删除）
        // 2. 合并算子（例如，矩阵乘算子中含有属性transA、transB，如果其输入存在transpose，且对最后两个维度做交换，就可以将transpose融入到矩阵乘算子的属性中去）
        // =================================== 作业 ===================================
        const OpVec &operators = getOperators();

        std::set<std::shared_ptr<OperatorObj>> opsToRemove;
        std::set<std::shared_ptr<TensorObj>> tensorsToRemove;

        // 替换输入连接的待处理记录
        std::vector<std::pair<std::shared_ptr<TensorObj>, std::shared_ptr<TensorObj>>> toReplace;
        for (auto &op : operators) {
            if (opsToRemove.count(op)) continue;

            auto outTensor = op->getOutput();
            if (!outTensor) continue;
            auto targets = outTensor->getTargets();
            if (targets.empty()) continue;

            auto targetOp = targets[0];  // 仅处理第一个后继

            // === 1. 相邻 transpose 互逆
            if (op->getOpType().underlying() == 10 && targetOp->getOpType().underlying() == 10) {
                auto t1 = std::dynamic_pointer_cast<TransposeObj>(op);
                auto t2 = std::dynamic_pointer_cast<TransposeObj>(targetOp);
                if (!t1 || !t2) continue;

                const auto &perm1 = t1->getPermute();
                const auto &perm2 = t2->getPermute();
                if (perm1.size() != perm2.size()) continue;

                bool inverse = true;
                for (size_t i = 0; i < perm1.size(); ++i) {
                    if ((size_t)perm2[perm1[i]] != i) {
                        inverse = false;
                        break;
                    }
                }

                if (inverse) {
                    opsToRemove.insert(t1);
                    opsToRemove.insert(t2);
                    tensorsToRemove.insert(outTensor);
                    tensorsToRemove.insert(targetOp->getOutput());

                    toReplace.emplace_back(t2->getOutput(), t1->getInputs(0));
                }
            }

            // === 2. 融合 transpose 到 matmul
            if (op->getOpType().underlying() == 10 && targetOp->getOpType().underlying() == 7) {
                auto trans = std::dynamic_pointer_cast<TransposeObj>(op);
                auto matmul = std::dynamic_pointer_cast<MatmulObj>(targetOp);
                if (!trans || !matmul) continue;

                const auto &perm = trans->getPermute();
                size_t sz = perm.size();
                if (sz >= 2 && perm[sz - 1] == static_cast<int>(sz - 2) &&
                    perm[sz - 2] == static_cast<int>(sz - 1)) {
                    if (matmul->getInputs(0) == trans->getOutput()) {
                        matmul->setTransA(true);
                        toReplace.emplace_back(trans->getOutput(), trans->getInputs(0));
                    } else if (matmul->getInputs(1) == trans->getOutput()) {
                        matmul->setTransB(true);
                        toReplace.emplace_back(trans->getOutput(), trans->getInputs(0));
                    }

                    opsToRemove.insert(trans);
                    tensorsToRemove.insert(trans->getOutput());
                }
            }
        }

        // === 替换连接
        for (auto &pair : toReplace) {
            auto &oldT = pair.first;
            auto &newT = pair.second;

            std::vector<std::shared_ptr<OperatorObj>> targetOps = oldT->getTargets();

            for (auto &op : targetOps) {
                op->replaceInput(oldT, newT);
                oldT->removeTarget(op);
                
                newT->addTarget(op);

                // 用 find/erase 操作原始 oldT->targets（先复制成可变 vector）
                auto allTargets = oldT->getTargets();
                auto it = std::find(allTargets.begin(), allTargets.end(), op);
                if (it != allTargets.end()) {
                    allTargets.erase(it);
                }
            }
        }

        // === 删除算子
        for (auto &op : opsToRemove) {
            auto out = op->getOutput();
            if (out && out->getSource() == op) {
                out->setSource(nullptr);
            }
            removeOperator(op);
        }

        // === 删除张量
        for (auto &tensor : tensorsToRemove) {
            removeTensor(tensor);
        }
    }

    Tensor GraphObj::getTensor(int fuid) const
    {
        for (auto tensor : tensors)
        {
            if (tensor->getFuid() == fuid)
            {
                return tensor;
            }
        }
        return nullptr;
    }

    void GraphObj::shape_infer()
    {
        for (auto &op : ops)
        {
            auto ans = op->inferShape();
            IT_ASSERT(ans.has_value());
            auto oldOutputs = op->getOutputs();
            IT_ASSERT(ans.value().size() == oldOutputs.size());
            // replace the old outputshape and size with new one
            for (int i = 0; i < (int)ans.value().size(); ++i)
            {
                auto newShape = ans.value()[i];
                auto oldShape = oldOutputs[i]->getDims();
                auto fuid = oldOutputs[i]->getFuid();
                if (newShape != oldShape)
                {
                    auto tensor = this->getTensor(fuid);
                    tensor->setShape(newShape);
                }
            }
        }
    }

    void GraphObj::dataMalloc()
    {
        // topological sorting first
        IT_ASSERT(topo_sort() == true);

        // =================================== 作业 ===================================
        // TODO：利用 allocator 给计算图分配内存
        // HINT: 获取分配好的内存指针后，可以调用 tensor 的 setDataBlob 函数给 tensor 绑定内存
        // =================================== 作业 ===================================
        size_t all_size = 0;
        std::vector<std::pair<Ref<TensorObj>, size_t>> tensor_sizes;
        for(auto &tensor : tensors){
            size_t tensor_size = tensor->getBytes();     // 获取张量大小
            all_size += tensor_size;
            tensor_sizes.emplace_back(tensor, tensor_size);
        }

        // 一次性分配所有内存
        size_t base_addr = allocator.alloc(all_size);
        void* base_ptr = allocator.getPtr();
        

        // 为每个tensor分配内存并绑定
        size_t current_offset = 0;
        for(auto &[tensor, size] : tensor_sizes) {
            // 计算当前tensor的内存地址
            void* tensor_data_ptr = static_cast<char*>(base_ptr) + current_offset;
            
            // 创建blob并绑定到tensor
            Blob blob = Ref<BlobObj>(new BlobObj(runtime, tensor_data_ptr));
            tensor->setDataBlob(blob);
            
            current_offset += size;
        }

        allocator.info();
    }

    Tensor GraphObj::addTensor(Shape dim, DataType dtype)
    {
        return tensors.emplace_back(make_ref<TensorObj>(dim, dtype, runtime));
    }

    Tensor GraphObj::addTensor(const Tensor &tensor)
    {
        IT_ASSERT(tensor->getRuntime() == runtime,
                  std::string("Tensor runtime mismatch: cannot add a tenosr in ") +
                      tensor->getRuntime()->toString() + " to " +
                      runtime->toString());
        tensors.emplace_back(tensor);
        return tensor;
    }

    TensorVec GraphObj::addTensor(const TensorVec &tensors)
    {
        for (auto &t : tensors)
            addTensor(t);
        return tensors;
    }

    // tensor's "source" and "target" must be in "ops".
    // tensor has no "source" and no "target" must not exist.
    // "inputs" or "outputs" of operators must be in "tensors"
    // "predecessors" and "successors" of an operator of "ops" must be in "ops".
    bool GraphObj::checkValid() const
    {
        for (auto tensor : tensors)
        {
            IT_ASSERT(!(tensor->getTargets().size() == 0 &&
                        nullptr == tensor->getSource()));
            for (auto op : tensor->getTargets())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), op) != ops.end());
            }
            auto op = tensor->getSource();
            IT_ASSERT(!(op && std::find(ops.begin(), ops.end(), op) == ops.end()));
        }
        for (auto op : ops)
        {
            for (auto tensor : op->getInputs())
            {
                IT_ASSERT(std::find(tensors.begin(), tensors.end(), tensor) !=
                          tensors.end());
            }
            for (auto tensor : op->getOutputs())
            {
                IT_ASSERT(std::find(tensors.begin(), tensors.end(), tensor) !=
                          tensors.end());
            }
            for (auto pre : op->getPredecessors())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), pre) != ops.end());
            }
            for (auto suc : op->getSuccessors())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), suc) != ops.end());
            }
        }
        std::set<UidBaseType> s;
        // check whether two tensors with the same FUID exist
        for (auto tensor : tensors)
        {
            int cnt = s.count(tensor->getFuid());
            IT_ASSERT(cnt == 0, std::to_string(tensor->getFuid()));
            s.insert(tensor->getFuid());
        }
        return true;
    }

} // namespace infini