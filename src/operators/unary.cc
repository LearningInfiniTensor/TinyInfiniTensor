#include "operators/unary.h"

namespace infini
{
    UnaryObj::UnaryObj(OpType type, GraphObj *graph, Tensor input, Tensor output)
        : OperatorObj(type, {input}, {output})
    {
        IT_ASSERT(checkValid(graph));
    }

    optional<vector<Shape>> UnaryObj::inferShape(const TensorVec &inputs)
    {
        const auto A = inputs[0];
        return {{A->getDims()}};
    }

    std::string UnaryObj::toString() const
    {
        std::ostringstream os;
        os << type.toString() << "[" << getGuid() << "]";
        os << "(";
        os << vecToString(inputs[0]->getDims()) << ",";
        os << "input=" << inputs[0]->getGuid() << ",";
        os << "output=" << outputs[0]->getGuid() << ")";
        return os.str();
    }

    ClipObj::ClipObj(GraphObj *graph, Tensor input, Tensor output,
                     std::optional<float> min, std::optional<float> max)
        : OperatorObj(OpType::Clip, {input}, {output}), minValue(min),
          maxValue(max)
    {
        IT_ASSERT(checkValid(graph));
    }

    optional<vector<Shape>> ClipObj::inferShape(const TensorVec &inputs)
    {
        // =================================== 作业 ===================================
        // TODO：返回经过 clip 操作后的 shape
        // REF: https://onnx.ai/onnx/operators/onnx__Clip.html#clip-13
        // =================================== 作业 ===================================
        auto A = inputs[0];

         // 获取输入张量的维度
        Shape inputShape = A->getDims();

        // 返回包含这个单一输出形状的 vector
        return std::vector<Shape>{inputShape};
    }

    std::string ClipObj::toString() const
    {
        std::ostringstream os;
        os << type.toString() << "[" << getGuid() << "]";
        os << "(";
        os << vecToString(inputs[0]->getDims()) << ",";
        os << "input=" << inputs[0]->getGuid() << ",";
        os << "output=" << outputs[0]->getGuid() << ")";
        return os.str();
    }

    CastObj::CastObj(GraphObj *graph, Tensor input, Tensor output, CastType type)
        : OperatorObj(OpType::Cast, {input}, {output}), castType(type)
    {
        IT_ASSERT(checkValid(graph));
    }

    vector<DataType> CastObj::inferDataType(const TensorVec &inputs) const
    {
        // =================================== 作业 ===================================
        // TODO：返回经过 cast 操作后, 输出 tensor 的数目和数据类型
        // REF_FILE: src/core/operator.cc
        // REF: https://onnx.ai/onnx/operators/onnx__Cast.html#cast-21
        // =================================== 作业 ===================================
        DataType data_type;
        switch (castType)
        {
        case CastType::Float2Float16:
            data_type = DataType::Float16;
            break;
        case CastType::Float2Int64:
            data_type = DataType::Int64;
            break;
        case CastType::Float2Int32:
            data_type = DataType::Int32;
            break;
        case CastType::Float2Int16:
            data_type = DataType::Int16;
            break;
        case CastType::Float2Int8:
            data_type = DataType::Int8;
            break;
        case CastType::Float2BFloat16:
            data_type = DataType::Float16;
            break;
        case CastType::Int322Float:
            data_type = DataType::Float32;
            break;
        case CastType::Int322Int8:
            data_type = DataType::Int8;
            break;
        case CastType::Int322Int16:
            data_type = DataType::Int16;
            break;
        case CastType::Int322Int64:
            data_type = DataType::Int64;
            break;
        case CastType::Int162Float:
            data_type = DataType::Float32;
            break;
        case CastType::Int162Int32:
            data_type = DataType::Int32;
            break;
        case CastType::Int82Float:
            data_type = DataType::Float32;
            break;
        case CastType::Int82Int16:
            data_type = DataType::Int16;
            break;
        case CastType::Int82Int32:
            data_type = DataType::Int32;
            break;
        case CastType::Uint82Float:
            data_type = DataType::Float32;
            break;
        case CastType::Uint82Int32:
            data_type = DataType::Int32;
            break;
        case CastType::Uint82Int64:
            data_type = DataType::Int64;
            break;
        case CastType::Int642Int32:
            data_type = DataType::Int32;
            break;
        case CastType::Int642Uint32:
            data_type = DataType::UInt32;
            break;
        case CastType::Int642Float:
            data_type = DataType::Float32;
            break;
        case CastType::Uint322Int64:
            data_type = DataType::Int64;
            break;
        case CastType::Float162Float:
            data_type = DataType::Float32;
            break;
        case CastType::BFloat162Float:
            data_type = DataType::Float32;
            break;
        case CastType::Float2Float:
            data_type = DataType::Float32;
            break;
        default:
            data_type = DataType::Undefine;
            break;
        }
        
        return {data_type};
    }

    optional<vector<Shape>> CastObj::inferShape(const TensorVec &inputs)
    {
        // =================================== 作业 ===================================
        // TODO：返回经过 cast 操作后的 shape
        // REF: https://onnx.ai/onnx/operators/onnx__Cast.html#cast-21
        // =================================== 作业 ===================================
        auto A = inputs[0];
        Shape outputshape = A->getDims();
        return std::vector<Shape>{outputshape};
    }

    std::string CastObj::toString() const
    {
        std::ostringstream os;
        os << type.toString() << "[" << getGuid() << "]";
        os << "(";
        os << "output=" << outputs[0]->getGuid() << ")";
        return os.str();
    }

    DataType CastObj::getOutputDataType() const
    {
        switch (castType)
        {
        case CastType::Float2Float16:
            return DataType::Float16;
        case CastType::Float2Int64:
            return DataType::Int64;
        case CastType::Float2Int32:
            return DataType::Int32;
        case CastType::Float2Int16:
            return DataType::Int16;
        case CastType::Float2Int8:
            return DataType::Int8;
        case CastType::Int322Float:
            return DataType::Float32;
        case CastType::Int322Int8:
            return DataType::Int8;
        case CastType::Int322Int16:
            return DataType::Int16;
        case CastType::Int162Float:
            return DataType::Float32;
        case CastType::Int162Int32:
            return DataType::Int32;
        case CastType::Int82Float:
            return DataType::Float32;
        case CastType::Int82Int16:
            return DataType::Int16;
        case CastType::Int82Int32:
            return DataType::Int32;
        case CastType::Uint82Float:
            return DataType::Float32;
        case CastType::Uint82Int32:
            return DataType::Int32;
        case CastType::Uint82Int64:
            return DataType::Int64;
        case CastType::Int322Int64:
            return DataType::Int64;
        case CastType::Int642Int32:
            return DataType::Int32;
        case CastType::Int642Uint32:
            return DataType::UInt32;
        case CastType::Int642Float:
            return DataType::Float32;
        case CastType::Uint322Int64:
            return DataType::Int64;
        case CastType::Float162Float:
            return DataType::Float32;
        case CastType::BFloat162Float:
            return DataType::Float32;
        case CastType::Float2BFloat16:
            return DataType::BFloat16;
        case CastType::Float2Float:
            return DataType::Float32;
        default:
            IT_TODO_HALT();
        }
    }
}; // namespace infini
