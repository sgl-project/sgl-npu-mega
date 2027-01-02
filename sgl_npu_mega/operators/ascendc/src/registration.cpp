// Loading this extension runs the static registrations linked from mk_operators
// and exposes generic, model-agnostic tensor layout verification helpers.
#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

struct LayoutSpec {
    bool is_none = false;
    uintptr_t data_ptr = 0;
    uintptr_t storage_id = 0;
    int64_t storage_offset = 0;
    int8_t scalar_type = -1;
    int8_t device_type = -1;
    int16_t device_index = -1;
    uint8_t ndim = 0;
    std::array<int64_t, 8> sizes{};
    std::array<int64_t, 8> strides{};
    std::vector<int64_t> extra_sizes;
    std::vector<int64_t> extra_strides;
};

inline uintptr_t storage_id(const at::Tensor &t) {
    return t.has_storage() ? reinterpret_cast<uintptr_t>(t.storage().unsafeGetStorageImpl()) : 0;
}

inline bool is_strided_storage_tensor(const at::Tensor &t) {
    return t.defined() && !t.is_nested() && t.layout() == c10::kStrided && t.has_storage();
}

bool capture_spec(PyObject *obj, LayoutSpec &out,
                  std::vector<c10::weak_intrusive_ptr<c10::StorageImpl>> *refs = nullptr) {
    if (obj == Py_None) {
        out = LayoutSpec{};
        out.is_none = true;
        return true;
    }
    if (!THPVariable_CheckExact(obj)) {
        return false;
    }
    const at::Tensor &t = THPVariable_Unpack(obj);
    if (!is_strided_storage_tensor(t)) {
        return false;
    }
    out = LayoutSpec{};
    out.is_none = false;
    out.data_ptr = reinterpret_cast<uintptr_t>(t.data_ptr());
    out.storage_id = storage_id(t);
    out.storage_offset = t.storage_offset();
    out.scalar_type = static_cast<int8_t>(t.scalar_type());
    const auto dev = t.device();
    out.device_type = static_cast<int8_t>(dev.type());
    out.device_index = static_cast<int16_t>(dev.index());
    const auto sz = t.sizes();
    const auto st = t.strides();
    const size_t n = sz.size();
    out.ndim = static_cast<uint8_t>(n <= 255 ? n : 255);
    if (n <= out.sizes.size()) {
        for (size_t i = 0; i < n; ++i) {
            out.sizes[i] = sz[i];
            out.strides[i] = st[i];
        }
    } else {
        out.extra_sizes.assign(sz.begin(), sz.end());
        out.extra_strides.assign(st.begin(), st.end());
    }
    if (refs != nullptr) {
        refs->push_back(t.storage().getWeakStorageImpl());
    }
    return true;
}

// 返回值：1=完全匹配，0=布局/指针/存储/类型不匹配，-1=遇到 Tensor 子类（需回退 Python 校验）
inline int check_one(PyObject *obj, const LayoutSpec &exp, bool check_address = true) {
    if (exp.is_none) {
        return (obj == Py_None) ? 1 : 0;
    }
    if (!THPVariable_CheckExact(obj)) {
        return THPVariable_Check(obj) ? -1 : 0;
    }
    const at::Tensor &t = THPVariable_Unpack(obj);
    if (!is_strided_storage_tensor(t)) {
        return 0;
    }
    if (check_address && (reinterpret_cast<uintptr_t>(t.data_ptr()) != exp.data_ptr
                          || t.storage_offset() != exp.storage_offset
                          || storage_id(t) != exp.storage_id)) {
        return 0;
    }
    if (static_cast<int8_t>(t.scalar_type()) != exp.scalar_type) {
        return 0;
    }
    const auto dev = t.device();
    if (static_cast<int8_t>(dev.type()) != exp.device_type ||
        static_cast<int16_t>(dev.index()) != exp.device_index) {
        return 0;
    }
    const auto sz = t.sizes();
    const auto st = t.strides();
    const size_t n = sz.size();
    const int64_t *exp_sz = exp.extra_sizes.empty() ? exp.sizes.data() : exp.extra_sizes.data();
    const int64_t *exp_st = exp.extra_sizes.empty() ? exp.strides.data() : exp.extra_strides.data();
    const size_t exp_n = exp.extra_sizes.empty() ? static_cast<size_t>(exp.ndim) : exp.extra_sizes.size();
    if (n != exp_n) {
        return 0;
    }
    for (size_t i = 0; i < n; ++i) {
        if (sz[i] != exp_sz[i] || st[i] != exp_st[i]) {
            return 0;
        }
    }
    return 1;
}

class TensorLayoutGuard {
public:
    explicit TensorLayoutGuard(py::sequence expected) {
        const py::ssize_t n = py::len(expected);
        specs_.resize(static_cast<size_t>(n));
        storage_refs_.reserve(static_cast<size_t>(n));
        for (py::ssize_t i = 0; i < n; ++i) {
            py::object item = expected[i];
            if (!capture_spec(item.ptr(), specs_[static_cast<size_t>(i)], &storage_refs_)) {
                throw py::value_error("TensorLayoutGuard requires exact strided torch.Tensor or None items");
            }
        }
    }

    int check_many(py::handle items) const {
        PyObject *seq = items.ptr();
        PyObject **elems = nullptr;
        Py_ssize_t len = 0;
        if (PyTuple_CheckExact(seq)) {
            len = PyTuple_GET_SIZE(seq);
            elems = reinterpret_cast<PyTupleObject *>(seq)->ob_item;
        } else if (PyList_CheckExact(seq)) {
            len = PyList_GET_SIZE(seq);
            elems = reinterpret_cast<PyListObject *>(seq)->ob_item;
        } else {
            return -1;
        }
        const size_t n = specs_.size();
        if (static_cast<size_t>(len) != n) {
            return 0;
        }
        for (size_t i = 0; i < n; ++i) {
            const int rc = check_one(elems[i], specs_[i]);
            if (rc != 1) {
                return rc;
            }
        }
        return 1;
    }

    // Match the shape, stride, dtype and device of dynamic inputs. Callers must
    // separately validate addresses before binding or replaying a static graph.
    bool check_layout(py::handle items) const {
        PyObject *current = items.ptr();
        if (!same_count(current)) {
            return false;
        }
        for (size_t i = 0; i < specs_.size(); ++i) {
            PyObject *item = PyTuple_GET_ITEM(current, i);
            if (specs_[i].is_none || check_one(item, specs_[i], false) != 1) {
                return false;
            }
        }
        return true;
    }

    // Require the exact captured Python objects and StorageImpls, even for equal-address aliases.
    int check_bound(py::handle items, py::handle refs) const {
        PyObject *cur = items.ptr(), *expected = refs.ptr();
        if (!same_count(cur) || !same_count(expected)) {
            return -1;
        }
        for (size_t i = 0; i < specs_.size(); ++i) {
            PyObject *obj = PyTuple_GET_ITEM(cur, i);
            if (obj != PyTuple_GET_ITEM(expected, i)) {
                return 0;
            }
            const int rc = check_one(obj, specs_[i]);
            if (rc != 1) {
                return rc;
            }
        }
        return 1;
    }

    // A source may be the captured view or a disjoint live input already staged by the host.
    // Return false for every other layout so the caller can perform its full alias and cast checks.
    bool check_staged(py::handle items, py::handle destinations) const {
        PyObject *cur = items.ptr(), *dst = destinations.ptr();
        if (!same_count(cur) || !same_count(dst)) {
            return false;
        }
        for (size_t i = 0; i < specs_.size(); ++i) {
            PyObject *obj = PyTuple_GET_ITEM(cur, i);
            PyObject *buf = PyTuple_GET_ITEM(dst, i);
            const auto &spec = specs_[i];
            if (spec.is_none || check_one(obj, spec, false) != 1 || !THPVariable_CheckExact(buf)) {
                return false;
            }
            const auto &src = THPVariable_Unpack(obj);
            const auto &target = THPVariable_Unpack(buf);
            if (!src.is_contiguous() || !src.numel() || !is_strided_storage_tensor(target)
                || src.device() != target.device()) {
                return false;
            }
            const auto ptr = reinterpret_cast<uintptr_t>(src.data_ptr());
            if (ptr == spec.data_ptr) {
                if (src.storage_offset() != spec.storage_offset || storage_id(src) != spec.storage_id) {
                    return false;
                }
                continue;
            }
            const auto &storage = target.storage();
            const auto base = reinterpret_cast<uintptr_t>(storage.data());
            if (ptr >= base ? ptr - base < storage.nbytes() : base - ptr < src.nbytes()) {
                return false;
            }
        }
        return true;
    }

private:
    bool same_count(PyObject *tuple) const {
        return PyTuple_CheckExact(tuple) && static_cast<size_t>(PyTuple_GET_SIZE(tuple)) == specs_.size();
    }

    std::vector<LayoutSpec> specs_;
    // Keep StorageImpl addresses unique through set_ without extending the lifetime of tensor data.
    std::vector<c10::weak_intrusive_ptr<c10::StorageImpl>> storage_refs_;
};

class TensorAttrGuard {
public:
    struct Entry {
        uint16_t owner_idx = 0;
        py::object attr;
        LayoutSpec spec;
    };

    explicit TensorAttrGuard(py::sequence entries) {
        const py::ssize_t n = py::len(entries);
        entries_.reserve(static_cast<size_t>(n));
        storage_refs_.reserve(static_cast<size_t>(n));
        for (py::ssize_t i = 0; i < n; ++i) {
            py::tuple item = py::cast<py::tuple>(entries[i]);
            if (py::len(item) != 3) {
                throw py::value_error("TensorAttrGuard entry must be (owner_idx, attr_name, tensor)");
            }
            const int64_t idx = py::cast<int64_t>(item[0]);
            if (idx < 0 || idx > 65535) {
                throw py::value_error("TensorAttrGuard owner_idx out of range");
            }
            PyObject *name_obj = item[1].ptr();
            if (!PyUnicode_Check(name_obj)) {
                throw py::value_error("TensorAttrGuard attr_name must be str");
            }
            Entry e;
            e.owner_idx = static_cast<uint16_t>(idx);
            if (!capture_spec(item[2].ptr(), e.spec, &storage_refs_)) {
                throw py::value_error("TensorAttrGuard requires exact strided torch.Tensor or None");
            }
            Py_INCREF(name_obj);
            PyUnicode_InternInPlace(&name_obj);
            e.attr = py::reinterpret_steal<py::object>(name_obj);
            num_owners_ = std::max(num_owners_, static_cast<size_t>(e.owner_idx) + 1);
            entries_.push_back(std::move(e));
        }
    }

    TensorAttrGuard(const TensorAttrGuard &) = delete;
    TensorAttrGuard &operator=(const TensorAttrGuard &) = delete;
    TensorAttrGuard(TensorAttrGuard &&) noexcept = default;

    ~TensorAttrGuard() {
        if (!entries_.empty() && Py_IsInitialized()) {
            py::gil_scoped_acquire gil;
            entries_.clear();
        }
    }

    int check_tuple(py::handle owners) const {
        PyObject *tup = owners.ptr();
        if (!PyTuple_CheckExact(tup) || static_cast<size_t>(PyTuple_GET_SIZE(tup)) < num_owners_) {
            return -1;
        }
        for (const auto &e : entries_) {
            PyObject *owner = PyTuple_GET_ITEM(tup, static_cast<Py_ssize_t>(e.owner_idx));
            PyObject *val = PyObject_GetAttr(owner, e.attr.ptr());
            if (val == nullptr) {
                if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                    PyErr_Clear();
                    // 缺失属性不静默当作 None 匹配，返回 -1 交由 Python 慢路径精确校验。
                    return -1;
                }
                throw py::error_already_set();
            }
            auto value = py::reinterpret_steal<py::object>(val);
            const int rc = check_one(value.ptr(), e.spec);
            if (rc != 1) {
                return rc;
            }
        }
        return 1;
    }

private:
    std::vector<Entry> entries_;
    std::vector<c10::weak_intrusive_ptr<c10::StorageImpl>> storage_refs_;
    size_t num_owners_ = 0;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<TensorLayoutGuard>(m, "TensorLayoutGuard")
        .def(py::init<py::sequence>())
        .def("check_many", &TensorLayoutGuard::check_many)
        .def("check_layout", &TensorLayoutGuard::check_layout)
        .def("check_bound", &TensorLayoutGuard::check_bound)
        .def("check_staged", &TensorLayoutGuard::check_staged);
    py::class_<TensorAttrGuard>(m, "TensorAttrGuard")
        .def(py::init<py::sequence>())
        .def("check_tuple", &TensorAttrGuard::check_tuple);
}
