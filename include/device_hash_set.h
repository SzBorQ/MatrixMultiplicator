#pragma once

#include "types.h"

// Prosty open-addressing hash set na device (klucze: index_t, puste = -1).
// capacity MUSI być potęgą 2.
struct DeviceHashSet
{
    index_t *table = nullptr;
    int capacity = 0;
    int size = 0;
};

__device__ inline int hs_hash(index_t key, int capacity)
{
    return static_cast<int>(
        (static_cast<unsigned int>(key) * 2654435761u) &
        static_cast<unsigned int>(capacity - 1));
}

__device__ inline void hs_clear(DeviceHashSet &hs)
{
    for (int i = 0; i < hs.capacity; ++i)
        hs.table[i] = -1;
    hs.size = 0;
}

// true  → klucz wstawiony po raz pierwszy
// false → duplikat albo tablica pełna
__device__ inline bool hs_insert(DeviceHashSet &hs, index_t key)
{
    int slot = hs_hash(key, hs.capacity);
    for (int probe = 0; probe < hs.capacity; ++probe)
    {
        const index_t cur = hs.table[slot];
        if (cur == key)
            return false;
        if (cur == -1)
        {
            hs.table[slot] = key;
            ++hs.size;
            return true;
        }
        slot = (slot + 1) & (hs.capacity - 1);
    }
    return false;
}

// Hash mapa: klucz + wartość (do fazy numerycznej SpGEMM).
struct DeviceHashMap
{
    index_t *keys = nullptr;
    value_t *vals = nullptr;
    int capacity = 0;
    int size = 0;
};

__device__ inline void hm_clear(DeviceHashMap &hm)
{
    for (int i = 0; i < hm.capacity; ++i)
        hm.keys[i] = -1;
    hm.size = 0;
}

// Nowe → vals = delta; istniejące → vals += delta.
// true  → nowy klucz, false → duplikat / przepełnienie
__device__ inline bool hm_insert_add(DeviceHashMap &hm, index_t key, value_t delta)
{
    int slot = hs_hash(key, hm.capacity);
    for (int probe = 0; probe < hm.capacity; ++probe)
    {
        const index_t cur = hm.keys[slot];
        if (cur == key)
        {
            hm.vals[slot] += delta;
            return false;
        }
        if (cur == -1)
        {
            hm.keys[slot] = key;
            hm.vals[slot] = delta;
            ++hm.size;
            return true;
        }
        slot = (slot + 1) & (hm.capacity - 1);
    }
    return false;
}
