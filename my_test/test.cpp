#include <iostream>
#include <map>

int main(){
    std::map<int, int> free_block{{0,20}, {123,40}, {200,100}};
    int addr = 40;
    auto next = free_block.lower_bound(addr);
    std::cout << std::prev(next)->first << std::endl;
    return 0;
}