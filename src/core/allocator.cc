#include "core/allocator.h"
#include <utility>

namespace infini
{
    Allocator::Allocator(Runtime runtime) : runtime(runtime)
    {
        used = 0;         // 当前使用的内存大小
        peak = 0;         // 峰值使用内存
        ptr = nullptr;    // 实际分配的大内存块起始指针

        // 'alignment' defaults to sizeof(uint64_t), because it is the length of
        // the longest data type currently supported by the DataType field of
        // the tensor
        alignment = sizeof(uint64_t);

        free_block[0] = 1024 * 1024 * 1024;
    }

    Allocator::~Allocator()
    {
        if (this->ptr != nullptr)
        {
            runtime->dealloc(this->ptr);
        }
    }

    size_t Allocator::alloc(size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        // pad the size to the multiple of alignment
        size = this->getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来分配内存，返回起始地址偏移量
        // =================================== 作业 ===================================
        for(auto it=free_block.begin();it!=free_block.end();++it){
            size_t addr = it->first;
            size_t blk_size = it->second;
            if(blk_size >= size){
                free_block.erase(it);
                if(blk_size > size){
                    free_block[addr + size] = blk_size + size;
                }
                used = size;
                peak = std::max(peak, used);
                return addr;
            }
        }

        // 若没有空闲块，从used开始分配
        size_t addr = used;
        used += size;
        peak = std::max(peak, used);

        return addr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        size = getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来回收内存
        // =================================== 作业 ===================================
        auto next = free_block.lower_bound(addr);    // 找到第一个 >= addr 的块
        auto prev = next == free_block.begin() ? free_block.end() : std::prev(next);

        bool merge_prev = (prev != free_block.end() && prev->first + prev->second == addr);
        bool merge_next = (next != free_block.end() && addr + size == next->first);

        if (merge_prev && merge_next) {
            // 向前向后都能合并
            prev->second += size + next->second;
            free_block.erase(next);
        } else if (merge_prev) {
            // 只能向前合并
            prev->second += size;
        } else if (merge_next) {
            // 只能向后合并
            size += next->second;
            free_block.erase(next);
            free_block[addr] = size;
        } else {
            // 不能合并，新插入一个空闲块
            free_block[addr] = size;
        }

        used -= size;
    }

    void *Allocator::getPtr()
    {
        if (this->ptr == nullptr)
        {
            this->ptr = runtime->alloc(this->peak);
            printf("Allocator really alloc: %p %lu bytes\n", this->ptr, peak);
        }
        return this->ptr;
    }

    size_t Allocator::getAlignedSize(size_t size)
    {
        return ((size - 1) / this->alignment + 1) * this->alignment;
    }

    void Allocator::info()
    {
        std::cout << "Used memory: " << this->used
                  << ", peak memory: " << this->peak << std::endl;
    }
}
