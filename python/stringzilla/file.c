/**
 *  @file python/stringzilla/file.c
 *  @author Ash Vardanian
 *  @date September 11, 2023
 *  @brief The @c File type - a memory-mapped file exposing its address range.
 */
#include "stringzilla.h" // `File`

/** Releases the memory mapping and OS handles held by a @c File, leaving it in the blank state
 *  produced by @c File_new, for @c File_dealloc and a @c File_init that fails. */
static void File_release_(File *self) {
#if STRINGZILLA_OS_WINDOWS_
    if (self->memory.start) {
        UnmapViewOfFile(self->memory.start);
        self->memory.start = NULL;
        self->memory.length = 0;
    }
    if (self->mapping_handle) {
        CloseHandle(self->mapping_handle);
        self->mapping_handle = NULL;
    }
    if (self->file_handle) {
        CloseHandle(self->file_handle);
        self->file_handle = NULL;
    }
#else
    if (self->memory.start) {
        munmap((void *)self->memory.start, self->memory.length);
        self->memory.start = NULL;
        self->memory.length = 0;
    }
    if (self->file_descriptor != -1) {
        close(self->file_descriptor);
        self->file_descriptor = -1;
    }
#endif
}

static void File_dealloc(File *self) {
    File_release_(self);
    sz_py_free_(self);
}

static PyObject *File_new(PyTypeObject *type, PyObject *positional_args, PyObject *named_args) {
    File *self;
    self = (File *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return PyErr_NoMemory();

#if STRINGZILLA_OS_WINDOWS_
    self->file_handle = NULL;
    self->mapping_handle = NULL;
#else
    self->file_descriptor = -1;
#endif
    self->memory.start = NULL;
    self->memory.length = 0;
    return (PyObject *)self;
}

static int File_init(File *self, PyObject *positional_args, PyObject *named_args) {
    // A `String` over this file reads the mapping, and an empty file maps none, so the handle tells
#if STRINGZILLA_OS_WINDOWS_
    int const is_open = self->file_handle != NULL;
#else
    int const is_open = self->file_descriptor != -1;
#endif
    if (is_open) {
        PyErr_SetString(PyExc_RuntimeError, "File() is already initialized");
        return -1;
    }
    if (PyTuple_Size(positional_args) != 1 || (named_args && PyDict_Size(named_args))) {
        PyErr_SetString(PyExc_TypeError, "File() takes exactly one positional argument: the path");
        return -1;
    }
    PyObject *const path_object = PyTuple_GetItem(positional_args, 0);
    if (!PyUnicode_Check(path_object)) {
        PyObject *type_name = sz_py_type_name_(Py_TYPE(path_object));
        PyErr_Format(PyExc_TypeError, "File() path must be a str, got %V", type_name, "?");
        Py_XDECREF(type_name);
        return -1;
    }
    Py_ssize_t path_length = 0;
    sz_cptr_t const path = PyUnicode_AsUTF8AndSize(path_object, &path_length);
    if (!path) return -1;
    if (strlen(path) != (size_t)path_length) {
        PyErr_SetString(PyExc_ValueError, "File() path contains an embedded null character");
        return -1;
    }

#if STRINGZILLA_OS_WINDOWS_
    DWORD path_attributes = GetFileAttributes(path);
    if (path_attributes == INVALID_FILE_ATTRIBUTES) {
        PyErr_SetString(PyExc_OSError, "Couldn't get file attributes!");
        return -1;
    }
    if (path_attributes & FILE_ATTRIBUTE_DIRECTORY) {
        PyErr_SetString(PyExc_ValueError, "The provided path is a directory, not a normal file!");
        return -1;
    }
    self->file_handle = CreateFile(path, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, 0);
    if (self->file_handle == INVALID_HANDLE_VALUE) {
        self->file_handle = NULL;
        PyErr_SetString(PyExc_OSError, "Couldn't map the file!");
        return -1;
    }

    LARGE_INTEGER file_size_raw;
    if (!GetFileSizeEx(self->file_handle, &file_size_raw)) {
        PyErr_SetString(PyExc_OSError, "Couldn't retrieve file size!");
        File_release_(self);
        return -1;
    }
    Py_ssize_t const file_length = (Py_ssize_t)file_size_raw.QuadPart;
    if (file_length < 0 || file_length != file_size_raw.QuadPart) {
        PyErr_SetString(PyExc_OverflowError, "File size exceeds the Python string limit");
        File_release_(self);
        return -1;
    }
    sz_size_t const file_size = (sz_size_t)file_length;
    if (file_size == 0) {
        // `CreateFileMapping` refuses empty files with `ERROR_FILE_INVALID`; expose an empty view.
        self->memory.start = NULL;
        self->memory.length = 0;
        return 0;
    }

    self->mapping_handle = CreateFileMapping(self->file_handle, 0, PAGE_READONLY, 0, 0, 0);
    if (self->mapping_handle == NULL) {
        PyErr_SetString(PyExc_OSError, "Couldn't map the file!");
        File_release_(self);
        return -1;
    }

    sz_ptr_t file = (sz_ptr_t)MapViewOfFile(self->mapping_handle, FILE_MAP_READ, 0, 0, file_size);
    if (file == NULL) {
        PyErr_SetString(PyExc_OSError, "Couldn't map the file!");
        File_release_(self);
        return -1;
    }
    self->memory.start = file;
    self->memory.length = file_size;
#else
    self->file_descriptor = open(path, O_RDONLY);
    if (self->file_descriptor == -1) {
        PyErr_Format(PyExc_OSError, "Couldn't open the file at '%s': %s", path, strerror(errno));
        return -1;
    }
    // No permissions are required on the file itself to get it's properties from the existing descriptor.
    // https://linux.die.net/man/2/fstat
    struct stat sb;
    if (fstat(self->file_descriptor, &sb) != 0) {
        PyErr_Format(PyExc_OSError, "Can't retrieve file size at '%s': %s", path, strerror(errno));
        File_release_(self);
        return -1;
    }
    // Check if it's a regular file
    if (!S_ISREG(sb.st_mode)) {
        PyErr_Format(PyExc_ValueError, "The provided path is not a normal file at '%s'", path);
        File_release_(self);
        return -1;
    }
    Py_ssize_t const file_length = (Py_ssize_t)sb.st_size;
    if (file_length < 0 || file_length != sb.st_size) {
        PyErr_SetString(PyExc_OverflowError, "File size exceeds the Python string limit");
        File_release_(self);
        return -1;
    }
    sz_size_t const file_size = (sz_size_t)file_length;
    if (file_size == 0) {
        // mmap rejects zero-length mappings (EINVAL); expose an empty file as an empty view
        self->memory.start = NULL;
        self->memory.length = 0;
        return 0;
    }
    void *map = mmap(NULL, file_size, PROT_READ, MAP_SHARED, self->file_descriptor, 0);
    if (map == MAP_FAILED) {
        PyErr_Format(PyExc_OSError, "Couldn't map the file at '%s': %s", path, strerror(errno));
        File_release_(self);
        return -1;
    }
    self->memory.start = map;
    self->memory.length = file_size;
#endif

    return 0;
}

static PyMethodDef File_methods[] = {//
                                     {NULL, NULL, 0, NULL}};

static char const doc_File[] =                                                               //
    "File(path, /)\n"                                                                        //
    "\n"                                                                                     //
    "Memory-mapped file class that exposes the memory range for low-level access.\n"         //
    "Provides efficient read-only access to file contents without loading into memory.\n"    //
    "\n"                                                                                     //
    "Args:\n"                                                                                //
    "  path (str): Path to the file to memory-map, read-only.\n"                             //
    "\n"                                                                                     //
    "Example:\n"                                                                             //
    "  >>> import os, tempfile, pathlib\n"                                                   //
    "  >>> path = os.path.join(tempfile.mkdtemp(), 'log.txt')\n"                             //
    "  >>> _ = pathlib.Path(path).write_text('error: disk full\\nok\\nerror: timeout\\n')\n" //
    "  >>> # Memory-map and scan in place - no copy into RAM, SIMD-accelerated:\n"           //
    "  >>> sz.String(sz.File(path)).count('error')\n"                                        //
    "  2";

PyTypeObject *FileType;

static PyType_Slot FileType_slots[] = {
    {Py_tp_doc, (void *)doc_File},   {Py_tp_methods, (void *)File_methods}, {Py_tp_new, (void *)File_new},
    {Py_tp_init, (void *)File_init}, {Py_tp_dealloc, (void *)File_dealloc}, {0, NULL},
};

PyType_Spec FileType_spec = {
    .name = "stringzilla.File",
    .basicsize = sizeof(File),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = FileType_slots,
};
