/**
 *  @file python/stringzilla/cipher.c
 *  @author Ash Vardanian
 *  @date August 4, 2026
 *  @brief AES-256 in counter mode and in Galois/counter mode.
 */
#include "stringzilla.h" // `sz_status_t`

/**
 *  @brief The class a refused Galois/counter mode tag raises, derived from @c ValueError.
 *
 *  A forged tag is a value-domain failure, so a caller who only guards against malformed input
 *  still catches a forgery, while a caller who must tell a forgery from a malformed argument
 *  names this class.
 */
PyObject *AuthenticationErrorType = NULL;

/** An expanded counter-mode schedule, wiped when the object is collected. */
typedef struct {
    PyObject ob_base;
    sz_aes256_key_t key;
} Aes256CtrKey;

/** An expanded schedule plus the Galois hash powers, wiped when the object is collected. */
typedef struct {
    PyObject ob_base;
    sz_aes256_gcm_key_t key;
} Aes256GcmKey;

/** A chunked authenticated seal, holding its own copy of the key. */
typedef struct {
    PyObject ob_base;
    sz_aes256_gcm_encryptor_t encryptor;
} Aes256GcmEncryptor;

/** A chunked authenticated open, holding its own copy of the key. */
typedef struct {
    PyObject ob_base;
    sz_aes256_gcm_decryptor_t decryptor;
} Aes256GcmDecryptor;

/** Exports a string-like object and confirms it spans exactly @p expected bytes. On failure sets a
 *  Python exception naming @p role and returns 0. */
static int sz_py_export_exact_bytes(PyObject *object, sz_size_t expected, char const *role, sz_cptr_t *start) {
    sz_size_t length;
    if (!sz_py_export_string_like(object, start, &length)) {
        wrap_current_exception("The argument must be string-like");
        return 0;
    }
    if (length != expected) {
        PyErr_Format(PyExc_ValueError, "%s must be exactly %zd bytes, received %zd", role, (Py_ssize_t)expected,
                     (Py_ssize_t)length);
        return 0;
    }
    return 1;
}

/** Reads the single @c secret argument every key constructor takes, positionally or by name, and
 *  its optional @c capabilities keyword, or sets a Python exception naming @p type_name and returns
 *  NULL on failure. */
static PyObject *sz_py_export_secret_argument(PyObject *args, PyObject *kwargs, char const *type_name,
                                              sz_capability_t *capabilities) {
    Py_ssize_t const positional_args_count = PyTuple_Size(args);
    if (positional_args_count > 1) {
        PyErr_Format(PyExc_TypeError, "%s() takes at most 1 positional argument", type_name);
        return NULL;
    }
    PyObject *secret_obj = positional_args_count == 1 ? PyTuple_GetItem(args, 0) : NULL;
    PyObject *capabilities_object = NULL;
    if (kwargs) {
        Py_ssize_t position = 0;
        PyObject *name, *value;
        while (PyDict_Next(kwargs, &position, &name, &value)) {
            if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) {
                capabilities_object = value;
                continue;
            }
            if (PyUnicode_CompareWithASCIIString(name, "secret") != 0) {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", name);
                return NULL;
            }
            if (secret_obj) {
                PyErr_SetString(PyExc_TypeError, "secret specified twice");
                return NULL;
            }
            secret_obj = value;
        }
    }
    if (!secret_obj) PyErr_Format(PyExc_TypeError, "%s() missing the required `secret` argument", type_name);
    if (!secret_obj || sz_py_export_capabilities(capabilities_object, capabilities) != 0) return NULL;
    return secret_obj;
}

static void Aes256CtrKey_dealloc(Aes256CtrKey *self) {
    sz_py_wipe_bytes(&self->key, sizeof(self->key));
    sz_py_free_(self);
}

static PyObject *Aes256CtrKey_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    sz_unused_(args);
    sz_unused_(kwds);
    Aes256CtrKey *self = (Aes256CtrKey *)PyType_GenericAlloc(type, 0);
    if (!self) return NULL;
    sz_u8_t const placeholder_secret[STRINGZILLA_AES256_KEY_LENGTH] = {0};
    sz_status_t const status = sz_aes256_key_init_best(&self->key, placeholder_secret, sz_cap_cpus_k, NULL);
    if (status != sz_success_k) {
        Py_DECREF(self);
        sz_py_raise_status(status, "Aes256CtrKey()");
        return NULL;
    }
    return (PyObject *)self;
}

static int Aes256CtrKey_init(Aes256CtrKey *self, PyObject *args, PyObject *kwargs) {
    sz_capability_t capabilities;
    PyObject *secret_obj = sz_py_export_secret_argument(args, kwargs, "Aes256CtrKey", &capabilities);
    if (!secret_obj) return -1;
    sz_cptr_t secret;
    if (!sz_py_export_exact_bytes(secret_obj, STRINGZILLA_AES256_KEY_LENGTH, "secret", &secret)) return -1;
    sz_status_t const status = sz_aes256_key_init_best(&self->key, (sz_u8_t const *)secret, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "Aes256CtrKey()");
        return -1;
    }
    return 0;
}

static PyObject *Aes256CtrKey_xor(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                  PyObject *args_names_tuple) {
    Aes256CtrKey *self = (Aes256CtrKey *)self_obj;

    // Parse arguments
    PyObject *text_obj = NULL;
    PyObject *nonce_obj = NULL;
    PyObject *offset_obj = NULL;
    PyObject *capabilities_object = NULL;

    // Get count of keyword arguments
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const total_args = positional_args_count + args_names_count;

    // Validate total argument count
    if (total_args < 2 || total_args > 4) {
        PyErr_SetString(PyExc_TypeError, "xor() expects `text`, `nonce`, and optional `offset` and `capabilities`");
        return NULL;
    }

    // Handle positional arguments
    if (positional_args_count >= 1) text_obj = args[0];
    if (positional_args_count >= 2) nonce_obj = args[1];
    if (positional_args_count >= 3) offset_obj = args[2];

    // Handle keyword arguments
    for (Py_ssize_t index = 0; index < args_names_count; ++index) {
        PyObject *const name = PyTuple_GetItem(args_names_tuple, index);
        PyObject *const value = args[positional_args_count + index];

        if (PyUnicode_CompareWithASCIIString(name, "text") == 0) {
            if (text_obj) {
                PyErr_SetString(PyExc_TypeError, "text specified twice");
                return NULL;
            }
            text_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "nonce") == 0) {
            if (nonce_obj) {
                PyErr_SetString(PyExc_TypeError, "nonce specified twice");
                return NULL;
            }
            nonce_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "offset") == 0) {
            if (offset_obj) {
                PyErr_SetString(PyExc_TypeError, "offset specified twice");
                return NULL;
            }
            offset_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) { capabilities_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", name);
            return NULL;
        }
    }

    // Validate all required arguments are provided
    if (!text_obj || !nonce_obj) {
        PyErr_SetString(PyExc_TypeError, "xor() missing required arguments");
        return NULL;
    }

    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(text_obj, &text.start, &text.length)) {
        wrap_current_exception("The text argument must be string-like");
        return NULL;
    }
    sz_cptr_t nonce;
    if (!sz_py_export_exact_bytes(nonce_obj, STRINGZILLA_AES256_NONCE_LENGTH, "nonce", &nonce)) return NULL;

    sz_u64_t byte_offset = 0;
    if (offset_obj) {
        if (!PyLong_Check(offset_obj)) {
            PyErr_SetString(PyExc_TypeError, "offset must be an integer");
            return NULL;
        }
        byte_offset = (sz_u64_t)PyLong_AsUnsignedLongLong(offset_obj);
        if (PyErr_Occurred()) return NULL;
    }

    PyObject *output_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)text.length);
    if (!output_obj) return NULL;
    sz_status_t const status = sz_aes256_ctr_xor_best(&self->key, (sz_u8_t const *)nonce, byte_offset, text.start,
                                                      text.length, (sz_ptr_t)PyBytes_AsString(output_obj), capabilities,
                                                      NULL);
    if (status != sz_success_k) {
        Py_DECREF(output_obj);
        sz_py_raise_status(status, "xor()");
        return NULL;
    }
    return output_obj;
}

static void Aes256GcmKey_dealloc(Aes256GcmKey *self) {
    sz_py_wipe_bytes(&self->key, sizeof(self->key));
    sz_py_free_(self);
}

static PyObject *Aes256GcmKey_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    sz_unused_(args);
    sz_unused_(kwds);
    Aes256GcmKey *self = (Aes256GcmKey *)PyType_GenericAlloc(type, 0);
    if (!self) return NULL;
    sz_u8_t const placeholder_secret[STRINGZILLA_AES256_KEY_LENGTH] = {0};
    sz_status_t const status = sz_aes256_gcm_key_init_best(&self->key, placeholder_secret, sz_cap_cpus_k, NULL);
    if (status != sz_success_k) {
        Py_DECREF(self);
        sz_py_raise_status(status, "Aes256GcmKey()");
        return NULL;
    }
    return (PyObject *)self;
}

static int Aes256GcmKey_init(Aes256GcmKey *self, PyObject *args, PyObject *kwargs) {
    sz_capability_t capabilities;
    PyObject *secret_obj = sz_py_export_secret_argument(args, kwargs, "Aes256GcmKey", &capabilities);
    if (!secret_obj) return -1;
    sz_cptr_t secret;
    if (!sz_py_export_exact_bytes(secret_obj, STRINGZILLA_AES256_KEY_LENGTH, "secret", &secret)) return -1;
    sz_status_t const status = sz_aes256_gcm_key_init_best(&self->key, (sz_u8_t const *)secret, capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "Aes256GcmKey()");
        return -1;
    }
    return 0;
}

static PyObject *Aes256GcmKey_encrypt(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                      PyObject *args_names_tuple) {
    Aes256GcmKey *self = (Aes256GcmKey *)self_obj;

    // Parse arguments
    PyObject *text_obj = NULL;
    PyObject *nonce_obj = NULL;
    PyObject *associated_obj = NULL;
    PyObject *capabilities_object = NULL;

    // Get count of keyword arguments
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const total_args = positional_args_count + args_names_count;

    // Validate total argument count
    if (total_args < 2 || total_args > 4) {
        PyErr_SetString(PyExc_TypeError,
                        "encrypt() expects `text`, `nonce`, and optional `associated` and `capabilities`");
        return NULL;
    }

    // Handle positional arguments
    if (positional_args_count >= 1) text_obj = args[0];
    if (positional_args_count >= 2) nonce_obj = args[1];
    if (positional_args_count >= 3) associated_obj = args[2];

    // Handle keyword arguments
    for (Py_ssize_t index = 0; index < args_names_count; ++index) {
        PyObject *const name = PyTuple_GetItem(args_names_tuple, index);
        PyObject *const value = args[positional_args_count + index];

        if (PyUnicode_CompareWithASCIIString(name, "text") == 0) {
            if (text_obj) {
                PyErr_SetString(PyExc_TypeError, "text specified twice");
                return NULL;
            }
            text_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "nonce") == 0) {
            if (nonce_obj) {
                PyErr_SetString(PyExc_TypeError, "nonce specified twice");
                return NULL;
            }
            nonce_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "associated") == 0) {
            if (associated_obj) {
                PyErr_SetString(PyExc_TypeError, "associated specified twice");
                return NULL;
            }
            associated_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) { capabilities_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", name);
            return NULL;
        }
    }

    // Validate all required arguments are provided
    if (!text_obj || !nonce_obj) {
        PyErr_SetString(PyExc_TypeError, "encrypt() missing required arguments");
        return NULL;
    }

    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(text_obj, &text.start, &text.length)) {
        wrap_current_exception("The text argument must be string-like");
        return NULL;
    }
    sz_cptr_t nonce;
    if (!sz_py_export_exact_bytes(nonce_obj, STRINGZILLA_AES256_NONCE_LENGTH, "nonce", &nonce)) return NULL;

    sz_string_view_t associated;
    associated.start = STRINGZILLA_NULL, associated.length = 0;
    if (associated_obj && associated_obj != Py_None &&
        !sz_py_export_string_like(associated_obj, &associated.start, &associated.length)) {
        wrap_current_exception("The associated argument must be string-like");
        return NULL;
    }

    PyObject *output_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)text.length);
    if (!output_obj) return NULL;
    sz_u8_t tag[STRINGZILLA_AES256_TAG_LENGTH];
    sz_status_t const status = sz_aes256_gcm_encrypt_best(
        &self->key, (sz_u8_t const *)nonce, associated.start, associated.length, text.start, text.length,
        (sz_ptr_t)PyBytes_AsString(output_obj), tag, capabilities, NULL);
    if (status != sz_success_k) {
        Py_DECREF(output_obj);
        sz_py_raise_status(status, "encrypt()");
        return NULL;
    }

    PyObject *tag_obj = PyBytes_FromStringAndSize((char const *)tag, STRINGZILLA_AES256_TAG_LENGTH);
    if (!tag_obj) {
        Py_DECREF(output_obj);
        return NULL;
    }
    PyObject *pair_obj = PyTuple_New(2);
    if (!pair_obj) {
        Py_DECREF(tag_obj);
        Py_DECREF(output_obj);
        return NULL;
    }
    PyTuple_SetItem(pair_obj, 0, output_obj);
    PyTuple_SetItem(pair_obj, 1, tag_obj);
    return pair_obj;
}

static PyObject *Aes256GcmKey_decrypt(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                      PyObject *args_names_tuple) {
    Aes256GcmKey *self = (Aes256GcmKey *)self_obj;

    // Parse arguments
    PyObject *text_obj = NULL;
    PyObject *nonce_obj = NULL;
    PyObject *tag_obj = NULL;
    PyObject *associated_obj = NULL;
    PyObject *capabilities_object = NULL;

    // Get count of keyword arguments
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const total_args = positional_args_count + args_names_count;

    // Validate total argument count
    if (total_args < 3 || total_args > 5) {
        PyErr_SetString(PyExc_TypeError,
                        "decrypt() expects `text`, `nonce`, `tag`, and optional `associated` and `capabilities`");
        return NULL;
    }

    // Handle positional arguments
    if (positional_args_count >= 1) text_obj = args[0];
    if (positional_args_count >= 2) nonce_obj = args[1];
    if (positional_args_count >= 3) tag_obj = args[2];
    if (positional_args_count >= 4) associated_obj = args[3];

    // Handle keyword arguments
    for (Py_ssize_t index = 0; index < args_names_count; ++index) {
        PyObject *const name = PyTuple_GetItem(args_names_tuple, index);
        PyObject *const value = args[positional_args_count + index];

        if (PyUnicode_CompareWithASCIIString(name, "text") == 0) {
            if (text_obj) {
                PyErr_SetString(PyExc_TypeError, "text specified twice");
                return NULL;
            }
            text_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "nonce") == 0) {
            if (nonce_obj) {
                PyErr_SetString(PyExc_TypeError, "nonce specified twice");
                return NULL;
            }
            nonce_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "tag") == 0) {
            if (tag_obj) {
                PyErr_SetString(PyExc_TypeError, "tag specified twice");
                return NULL;
            }
            tag_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "associated") == 0) {
            if (associated_obj) {
                PyErr_SetString(PyExc_TypeError, "associated specified twice");
                return NULL;
            }
            associated_obj = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) { capabilities_object = value; }
        else {
            PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", name);
            return NULL;
        }
    }

    // Validate all required arguments are provided
    if (!text_obj || !nonce_obj || !tag_obj) {
        PyErr_SetString(PyExc_TypeError, "decrypt() missing required arguments");
        return NULL;
    }

    sz_capability_t capabilities;
    if (sz_py_export_capabilities(capabilities_object, &capabilities) != 0) return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(text_obj, &text.start, &text.length)) {
        wrap_current_exception("The text argument must be string-like");
        return NULL;
    }
    sz_cptr_t nonce, tag;
    if (!sz_py_export_exact_bytes(nonce_obj, STRINGZILLA_AES256_NONCE_LENGTH, "nonce", &nonce)) return NULL;
    if (!sz_py_export_exact_bytes(tag_obj, STRINGZILLA_AES256_TAG_LENGTH, "tag", &tag)) return NULL;

    sz_string_view_t associated;
    associated.start = STRINGZILLA_NULL, associated.length = 0;
    if (associated_obj && associated_obj != Py_None &&
        !sz_py_export_string_like(associated_obj, &associated.start, &associated.length)) {
        wrap_current_exception("The associated argument must be string-like");
        return NULL;
    }

    PyObject *output_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)text.length);
    if (!output_obj) return NULL;
    sz_status_t const status = sz_aes256_gcm_decrypt_best(
        &self->key, (sz_u8_t const *)nonce, associated.start, associated.length, text.start, text.length,
        (sz_ptr_t)PyBytes_AsString(output_obj), (sz_u8_t const *)tag, capabilities, NULL);
    if (status != sz_success_k) {
        Py_DECREF(output_obj);
        if (status == sz_authentication_failed_k)
            PyErr_SetString(AuthenticationErrorType, "The tag does not authenticate this ciphertext");
        else sz_py_raise_status(status, "decrypt()");
        return NULL;
    }
    return output_obj;
}

/** Reads the @p key and @p nonce arguments both chunked types take, positionally or by name, and
 *  their optional @c capabilities keyword. On failure sets a Python exception naming @p type_name
 *  and returns 0. */
static int sz_py_export_key_and_nonce_arguments(PyObject *args, PyObject *kwargs, char const *type_name,
                                                Aes256GcmKey const **key, sz_cptr_t *nonce,
                                                sz_capability_t *capabilities) {
    Py_ssize_t const positional_args_count = PyTuple_Size(args);
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "%s() takes at most 2 positional arguments", type_name);
        return 0;
    }
    PyObject *key_obj = positional_args_count >= 1 ? PyTuple_GetItem(args, 0) : NULL;
    PyObject *nonce_obj = positional_args_count >= 2 ? PyTuple_GetItem(args, 1) : NULL;
    PyObject *capabilities_object = NULL;

    if (kwargs) {
        Py_ssize_t position = 0;
        PyObject *name, *value;
        while (PyDict_Next(kwargs, &position, &name, &value)) {
            if (PyUnicode_CompareWithASCIIString(name, "key") == 0) {
                if (key_obj) {
                    PyErr_SetString(PyExc_TypeError, "key specified twice");
                    return 0;
                }
                key_obj = value;
            }
            else if (PyUnicode_CompareWithASCIIString(name, "nonce") == 0) {
                if (nonce_obj) {
                    PyErr_SetString(PyExc_TypeError, "nonce specified twice");
                    return 0;
                }
                nonce_obj = value;
            }
            else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) { capabilities_object = value; }
            else {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument: %S", name);
                return 0;
            }
        }
    }
    if (sz_py_export_capabilities(capabilities_object, capabilities) != 0) return 0;

    if (!key_obj || !nonce_obj) {
        PyErr_Format(PyExc_TypeError, "%s() missing the required `key` and `nonce` arguments", type_name);
        return 0;
    }
    if (!PyObject_TypeCheck(key_obj, Aes256GcmKeyType)) {
        PyErr_SetString(PyExc_TypeError, "key must be an Aes256GcmKey object");
        return 0;
    }
    if (!sz_py_export_exact_bytes(nonce_obj, STRINGZILLA_AES256_NONCE_LENGTH, "nonce", nonce)) return 0;
    *key = (Aes256GcmKey const *)key_obj;
    return 1;
}

static void Aes256GcmEncryptor_dealloc(Aes256GcmEncryptor *self) {
    sz_py_wipe_bytes(&self->encryptor, sizeof(self->encryptor));
    sz_py_free_(self);
}

static PyObject *Aes256GcmEncryptor_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    sz_unused_(args);
    sz_unused_(kwds);
    Aes256GcmEncryptor *self = (Aes256GcmEncryptor *)PyType_GenericAlloc(type, 0);
    if (!self) return NULL;
    sz_u8_t const placeholder_secret[STRINGZILLA_AES256_KEY_LENGTH] = {0};
    sz_u8_t const placeholder_nonce[STRINGZILLA_AES256_NONCE_LENGTH] = {0};
    sz_aes256_gcm_key_t placeholder_key;
    sz_status_t status = sz_aes256_gcm_key_init_best(&placeholder_key, placeholder_secret, sz_cap_cpus_k, NULL);
    if (status == sz_success_k)
        status = sz_aes256_gcm_encryptor_init_best(&self->encryptor, &placeholder_key, placeholder_nonce, sz_cap_cpus_k,
                                                   NULL);
    sz_py_wipe_bytes(&placeholder_key, sizeof(placeholder_key));
    if (status != sz_success_k) {
        Py_DECREF(self);
        sz_py_raise_status(status, "Aes256GcmEncryptor()");
        return NULL;
    }
    return (PyObject *)self;
}

static int Aes256GcmEncryptor_init(Aes256GcmEncryptor *self, PyObject *args, PyObject *kwargs) {
    Aes256GcmKey const *key;
    sz_cptr_t nonce;
    sz_capability_t capabilities;
    if (!sz_py_export_key_and_nonce_arguments(args, kwargs, "Aes256GcmEncryptor", &key, &nonce, &capabilities))
        return -1;
    sz_status_t const status = sz_aes256_gcm_encryptor_init_best(&self->encryptor, &key->key, (sz_u8_t const *)nonce,
                                                                 capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "Aes256GcmEncryptor()");
        return -1;
    }
    return 0;
}

static PyObject *Aes256GcmEncryptor_associate(PyObject *self_obj, PyObject *const *args,
                                              Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    Aes256GcmEncryptor *self = (Aes256GcmEncryptor *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 1, "associate", &capabilities))
        return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(args[0], &text.start, &text.length)) {
        wrap_current_exception("Argument must be string-like");
        return NULL;
    }
    sz_status_t const status = sz_aes256_gcm_encryptor_associate_best(&self->encryptor, text.start, text.length,
                                                                      capabilities, NULL);
    if (status != sz_success_k) {
        if (status == sz_unexpected_dimensions_k)
            PyErr_SetString(PyExc_ValueError, "associate() must precede the first encrypt() and digest()");
        else sz_py_raise_status(status, "associate()");
        return NULL;
    }
    Py_INCREF(self_obj);
    return self_obj;
}

static PyObject *Aes256GcmEncryptor_encrypt(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                            PyObject *args_names_tuple) {
    Aes256GcmEncryptor *self = (Aes256GcmEncryptor *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 1, "encrypt", &capabilities))
        return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(args[0], &text.start, &text.length)) {
        wrap_current_exception("Argument must be string-like");
        return NULL;
    }
    PyObject *output_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)text.length);
    if (!output_obj) return NULL;
    sz_status_t const status = sz_aes256_gcm_encryptor_update_best(
        &self->encryptor, text.start, text.length, (sz_ptr_t)PyBytes_AsString(output_obj), capabilities, NULL);
    if (status != sz_success_k) {
        Py_DECREF(output_obj);
        if (status == sz_overflow_risk_k)
            PyErr_SetString(PyExc_OverflowError, "encrypt() passed 2**36 - 32 bytes, or digest() ended the message");
        else sz_py_raise_status(status, "encrypt()");
        return NULL;
    }
    return output_obj;
}

static PyObject *Aes256GcmEncryptor_digest(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                           PyObject *args_names_tuple) {
    Aes256GcmEncryptor *self = (Aes256GcmEncryptor *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 0, "digest", &capabilities))
        return NULL;
    sz_u8_t tag[STRINGZILLA_AES256_TAG_LENGTH];
    sz_status_t const status = sz_aes256_gcm_encryptor_digest_best(&self->encryptor, tag, capabilities, NULL);
    if (status != sz_success_k) {
        if (status == sz_overflow_risk_k) PyErr_SetString(PyExc_OverflowError, "digest() already ended the message");
        else sz_py_raise_status(status, "digest()");
        return NULL;
    }
    return PyBytes_FromStringAndSize((char const *)tag, STRINGZILLA_AES256_TAG_LENGTH);
}

static void Aes256GcmDecryptor_dealloc(Aes256GcmDecryptor *self) {
    sz_py_wipe_bytes(&self->decryptor, sizeof(self->decryptor));
    sz_py_free_(self);
}

static PyObject *Aes256GcmDecryptor_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    sz_unused_(args);
    sz_unused_(kwds);
    Aes256GcmDecryptor *self = (Aes256GcmDecryptor *)PyType_GenericAlloc(type, 0);
    if (!self) return NULL;
    sz_u8_t const placeholder_secret[STRINGZILLA_AES256_KEY_LENGTH] = {0};
    sz_u8_t const placeholder_nonce[STRINGZILLA_AES256_NONCE_LENGTH] = {0};
    sz_aes256_gcm_key_t placeholder_key;
    sz_status_t status = sz_aes256_gcm_key_init_best(&placeholder_key, placeholder_secret, sz_cap_cpus_k, NULL);
    if (status == sz_success_k)
        status = sz_aes256_gcm_decryptor_init_best(&self->decryptor, &placeholder_key, placeholder_nonce, sz_cap_cpus_k,
                                                   NULL);
    sz_py_wipe_bytes(&placeholder_key, sizeof(placeholder_key));
    if (status != sz_success_k) {
        Py_DECREF(self);
        sz_py_raise_status(status, "Aes256GcmDecryptor()");
        return NULL;
    }
    return (PyObject *)self;
}

static int Aes256GcmDecryptor_init(Aes256GcmDecryptor *self, PyObject *args, PyObject *kwargs) {
    Aes256GcmKey const *key;
    sz_cptr_t nonce;
    sz_capability_t capabilities;
    if (!sz_py_export_key_and_nonce_arguments(args, kwargs, "Aes256GcmDecryptor", &key, &nonce, &capabilities))
        return -1;
    sz_status_t const status = sz_aes256_gcm_decryptor_init_best(&self->decryptor, &key->key, (sz_u8_t const *)nonce,
                                                                 capabilities, NULL);
    if (status != sz_success_k) {
        sz_py_raise_status(status, "Aes256GcmDecryptor()");
        return -1;
    }
    return 0;
}

static PyObject *Aes256GcmDecryptor_associate(PyObject *self_obj, PyObject *const *args,
                                              Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    Aes256GcmDecryptor *self = (Aes256GcmDecryptor *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 1, "associate", &capabilities))
        return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(args[0], &text.start, &text.length)) {
        wrap_current_exception("Argument must be string-like");
        return NULL;
    }
    sz_status_t const status = sz_aes256_gcm_decryptor_associate_best(&self->decryptor, text.start, text.length,
                                                                      capabilities, NULL);
    if (status != sz_success_k) {
        if (status == sz_unexpected_dimensions_k)
            PyErr_SetString(PyExc_ValueError, "associate() must precede the first decrypt_unverified()");
        else sz_py_raise_status(status, "associate()");
        return NULL;
    }
    Py_INCREF(self_obj);
    return self_obj;
}

static PyObject *Aes256GcmDecryptor_decrypt_unverified(PyObject *self_obj, PyObject *const *args,
                                                       Py_ssize_t positional_args_count, PyObject *args_names_tuple) {
    Aes256GcmDecryptor *self = (Aes256GcmDecryptor *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 1, "decrypt_unverified",
                                         &capabilities))
        return NULL;
    sz_string_view_t text;
    if (!sz_py_export_string_like(args[0], &text.start, &text.length)) {
        wrap_current_exception("Argument must be string-like");
        return NULL;
    }
    PyObject *output_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)text.length);
    if (!output_obj) return NULL;
    sz_status_t const status = sz_aes256_gcm_decryptor_update_unverified_best(
        &self->decryptor, text.start, text.length, (sz_ptr_t)PyBytes_AsString(output_obj), capabilities, NULL);
    if (status != sz_success_k) {
        Py_DECREF(output_obj);
        sz_py_raise_status(status, "decrypt_unverified()");
        return NULL;
    }
    return output_obj;
}

static PyObject *Aes256GcmDecryptor_verify(PyObject *self_obj, PyObject *const *args, Py_ssize_t positional_args_count,
                                           PyObject *args_names_tuple) {
    Aes256GcmDecryptor *self = (Aes256GcmDecryptor *)self_obj;
    sz_capability_t capabilities;
    if (sz_py_export_method_capabilities(args, positional_args_count, args_names_tuple, 1, "verify", &capabilities))
        return NULL;
    sz_cptr_t tag;
    if (!sz_py_export_exact_bytes(args[0], STRINGZILLA_AES256_TAG_LENGTH, "tag", &tag)) return NULL;
    sz_status_t const status = sz_aes256_gcm_decryptor_verify_best(&self->decryptor, (sz_u8_t const *)tag, capabilities,
                                                                   NULL);
    if (status == sz_authentication_failed_k) {
        PyErr_SetString(AuthenticationErrorType, "The tag does not authenticate this ciphertext");
        return NULL;
    }
    if (status != sz_success_k) {
        sz_py_raise_status(status, "verify()");
        return NULL;
    }
    Py_RETURN_NONE;
}

char const doc_AuthenticationError[] =                                                         //
    "Raised when a Galois/counter mode tag does not authenticate the bytes it accompanies.\n"  //
    "\n"                                                                                       //
    "Derives from `ValueError`, so code guarding only against malformed input still stops a\n" //
    "forgery, and the plaintext is never returned alongside it.\n"                             //
    "\n"                                                                                       //
    "Example:\n"                                                                               //
    "  >>> issubclass(sz.AuthenticationError, ValueError)\n"                                   //
    "  True";

static char const doc_Aes256CtrKey[] =                                                             //
    "Aes256CtrKey(secret, *, capabilities=None)\n"                                                 //
    "\n"                                                                                           //
    "AES-256 in counter mode, abbreviated CTR: unauthenticated, seekable, and its own inverse.\n"  //
    "The 32-byte secret is expanded once into a round-key schedule the object holds and wipes\n"   //
    "when it is collected.\n"                                                                      //
    "\n"                                                                                           //
    "Args:\n"                                                                                      //
    "  secret (str | bytes): Exactly 32 secret bytes.\n"                                           //
    "  capabilities (Capability, optional): Capabilities to set it up with, defaulting to the\n"   //
    "    CPU's enabled ones; every method takes its own, as it keeps none.\n"                      //
    "Raises:\n"                                                                                    //
    "  ValueError: If the secret is not exactly 32 bytes long.\n"                                  //
    "Note:\n"                                                                                      //
    "  A nonce must never repeat under one secret; reuse exposes the exclusive-or of two texts.\n" //
    "\n"                                                                                           //
    "Example:\n"                                                                                   //
    "  >>> key = sz.Aes256CtrKey(bytes(32))\n"                                                     //
    "  >>> key.xor(key.xor(b'hello', bytes(12)), bytes(12))\n"                                     //
    "  b'hello'";

static char const doc_Aes256CtrKey_xor[] =                                                                //
    "xor(text, nonce, offset=0, *, capabilities=None) -> bytes\n"                                         //
    "\n"                                                                                                  //
    "Exclusive-or `text` against the keystream, encrypting or decrypting with the same call.\n"           //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  text (str | bytes): The bytes to transform.\n"                                                     //
    "  nonce (str | bytes): Exactly 12 nonce bytes, never repeated under one secret.\n"                   //
    "    Every 2**36 bytes of a stream use up one more nonce, counting up from this one.\n"               //
    "  offset (int, optional): Absolute byte position of `text` in the stream. Defaults to 0.\n"          //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  bytes: As many bytes as `text` holds.\n"                                                           //
    "Raises:\n"                                                                                           //
    "  ValueError: If the nonce is not exactly 12 bytes long.\n"                                          //
    "\n"                                                                                                  //
    "Example:\n"                                                                                          //
    "  >>> key, nonce = sz.Aes256CtrKey(bytes(32)), bytes(12)\n"                                          //
    "  >>> whole = key.xor(bytes(64), nonce)\n"                                                           //
    "  >>> key.xor(bytes(16), nonce, offset=32) == whole[32:48]\n"                                        //
    "  True";

static char const doc_Aes256GcmKey[] =                                                              //
    "Aes256GcmKey(secret, *, capabilities=None)\n"                                                  //
    "\n"                                                                                            //
    "AES-256 in Galois/counter mode, abbreviated GCM: authenticated, and therefore not seekable.\n" //
    "The 32-byte secret is expanded once into a schedule and the Galois hash powers, also called\n" //
    "GHASH, and is wiped on collection.\n"                                                          //
    "\n"                                                                                            //
    "Args:\n"                                                                                       //
    "  secret (str | bytes): Exactly 32 secret bytes.\n"                                            //
    "  capabilities (Capability, optional): Capabilities to set it up with, defaulting to the\n"    //
    "    CPU's enabled ones; every method takes its own, as it keeps none.\n"                       //
    "Raises:\n"                                                                                     //
    "  ValueError: If the secret is not exactly 32 bytes long.\n"                                   //
    "Note:\n"                                                                                       //
    "  Reusing a nonce here exposes the hash subkey, after which every message can be forged.\n"    //
    "\n"                                                                                            //
    "Example:\n"                                                                                    //
    "  >>> key = sz.Aes256GcmKey(bytes(32))\n"                                                      //
    "  >>> ciphertext, tag = key.encrypt(b'hello', bytes(12))\n"                                    //
    "  >>> key.decrypt(ciphertext, bytes(12), tag)\n"                                               //
    "  b'hello'";

static char const doc_Aes256GcmKey_encrypt[] =                                                            //
    "encrypt(text, nonce, associated=None, *, capabilities=None) -> (bytes, bytes)\n"                     //
    "\n"                                                                                                  //
    "Encrypt `text` and authenticate both it and `associated`, returning ciphertext and tag.\n"           //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  text (str | bytes): The plaintext.\n"                                                              //
    "  nonce (str | bytes): Exactly 12 nonce bytes, never repeated under one secret.\n"                   //
    "  associated (str | bytes, optional): Bytes authenticated but not encrypted.\n"                      //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  tuple: The ciphertext, as long as `text`, and the 16-byte tag.\n"                                  //
    "Raises:\n"                                                                                           //
    "  ValueError: If the nonce is not exactly 12 bytes long.\n"                                          //
    "  OverflowError: If the message passes 2**36 - 32 bytes.\n"                                          //
    "\n"                                                                                                  //
    "Example:\n"                                                                                          //
    "  >>> ciphertext, tag = sz.Aes256GcmKey(bytes(32)).encrypt(b'hi', bytes(12), b'header')\n"           //
    "  >>> len(ciphertext), len(tag)\n"                                                                   //
    "  (2, 16)";

static char const doc_Aes256GcmKey_decrypt[] =                                                            //
    "decrypt(text, nonce, tag, associated=None, *, capabilities=None) -> bytes\n"                         //
    "\n"                                                                                                  //
    "Check `tag` against the ciphertext and associated data, then return the plaintext.\n"                //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  text (str | bytes): The ciphertext.\n"                                                             //
    "  nonce (str | bytes): The 12 nonce bytes used to encrypt.\n"                                        //
    "  tag (str | bytes): The 16-byte tag to check.\n"                                                    //
    "  associated (str | bytes, optional): The same bytes passed to `encrypt`.\n"                         //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  bytes: The plaintext, as long as `text`.\n"                                                        //
    "Raises:\n"                                                                                           //
    "  AuthenticationError: If the tag does not match, in which case nothing is returned.\n"              //
    "  OverflowError: If the message passes 2**36 - 32 bytes.\n"                                          //
    "\n"                                                                                                  //
    "Example:\n"                                                                                          //
    "  >>> key, nonce = sz.Aes256GcmKey(bytes(32)), bytes(12)\n"                                          //
    "  >>> ciphertext, tag = key.encrypt(b'hello', nonce)\n"                                              //
    "  >>> key.decrypt(ciphertext, nonce, tag)\n"                                                         //
    "  b'hello'";

static char const doc_Aes256GcmEncryptor[] =                                                       //
    "Aes256GcmEncryptor(key, nonce, *, capabilities=None)\n"                                       //
    "\n"                                                                                           //
    "The same Galois/counter mode construction as `Aes256GcmKey`, sealing a message in chunks.\n"  //
    "Chunk boundaries are invisible to the result. Opening a message uses `Aes256GcmDecryptor`,\n" //
    "a separate type because the tag absorbs ciphertext in both directions, which is the output\n" //
    "when sealing and the input when opening. Copies the key, so it cannot outlive it.\n"          //
    "\n"                                                                                           //
    "Args:\n"                                                                                      //
    "  key (Aes256GcmKey): The expanded key, copied into the encryptor.\n"                         //
    "  nonce (str | bytes): Exactly 12 nonce bytes, never repeated under one secret.\n"            //
    "  capabilities (Capability, optional): Capabilities to set it up with, defaulting to the\n"   //
    "    CPU's enabled ones; every method takes its own, as it keeps none.\n"                      //
    "\n"                                                                                           //
    "Example:\n"                                                                                   //
    "  >>> key, nonce = sz.Aes256GcmKey(bytes(32)), bytes(12)\n"                                   //
    "  >>> sealed = sz.Aes256GcmEncryptor(key, nonce)\n"                                           //
    "  >>> ciphertext, tag = key.encrypt(b'hello', nonce)\n"                                       //
    "  >>> sealed.encrypt(b'hel') + sealed.encrypt(b'lo') == ciphertext\n"                         //
    "  True";

static char const doc_Aes256GcmEncryptor_associate[] =                                                    //
    "associate(data, *, capabilities=None) -> Aes256GcmEncryptor\n"                                       //
    "\n"                                                                                                  //
    "Absorb bytes that are authenticated but not encrypted, and return self for chaining.\n"              //
    "All associated data must be absorbed before the first message chunk.\n"                              //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  data (str | bytes): Associated bytes, such as a routing header.\n"                                 //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  Aes256GcmEncryptor: The same object, enabling `sealed.associate(a).associate(b)`.\n"               //
    "Raises:\n"                                                                                           //
    "  ValueError: If a message chunk or the tag came first.\n"                                           //
    "Example:\n"                                                                                          //
    "  >>> key, nonce = sz.Aes256GcmKey(bytes(32)), bytes(12)\n"                                          //
    "  >>> sealed = sz.Aes256GcmEncryptor(key, nonce).associate(b'head')\n"                               //
    "  >>> ciphertext, tag = key.encrypt(b'body', nonce, b'head')\n"                                      //
    "  >>> sealed.encrypt(b'body') == ciphertext\n"                                                       //
    "  True";

static char const doc_Aes256GcmEncryptor_encrypt[] =                                                      //
    "encrypt(data, *, capabilities=None) -> bytes\n"                                                      //
    "\n"                                                                                                  //
    "Encrypt one chunk and absorb its ciphertext into the running tag.\n"                                 //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  data (str | bytes): The plaintext chunk.\n"                                                        //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  bytes: The ciphertext chunk, as long as `data`.\n"                                                 //
    "Raises:\n"                                                                                           //
    "  OverflowError: If the message passes 2**36 - 32 bytes, or `digest` ended it.\n"                    //
    "Example:\n"                                                                                          //
    "  >>> sealed = sz.Aes256GcmEncryptor(sz.Aes256GcmKey(bytes(32)), bytes(12))\n"                       //
    "  >>> len(sealed.encrypt(b'chunk'))\n"                                                               //
    "  5";

static char const doc_Aes256GcmEncryptor_digest[] =                                                    //
    "digest(*, capabilities=None) -> bytes\n"                                                          //
    "\n"                                                                                               //
    "End the message and return its 16-byte tag, after which the seal takes no more calls. The tags\n" //
    "of a message and of its continuation would together reveal how to forge others.\n"                //
    "\n"                                                                                               //
    "Returns:\n"                                                                                       //
    "  bytes: The 16-byte authentication tag.\n"                                                       //
    "Raises:\n"                                                                                        //
    "  OverflowError: If an earlier call has already ended the message.\n"                             //
    "Example:\n"                                                                                       //
    "  >>> key, nonce = sz.Aes256GcmKey(bytes(32)), bytes(12)\n"                                       //
    "  >>> sealed = sz.Aes256GcmEncryptor(key, nonce)\n"                                               //
    "  >>> _ = sealed.encrypt(b'hello')\n"                                                             //
    "  >>> ciphertext, tag = key.encrypt(b'hello', nonce)\n"                                           //
    "  >>> sealed.digest() == tag\n"                                                                   //
    "  True";

static char const doc_Aes256GcmDecryptor[] =                                                     //
    "Aes256GcmDecryptor(key, nonce, *, capabilities=None)\n"                                     //
    "\n"                                                                                         //
    "The same Galois/counter mode construction as `Aes256GcmKey`, opening a message in chunks\n" //
    "and checking its tag at the end. Chunk boundaries are invisible to the result. Sealing a\n" //
    "message uses `Aes256GcmEncryptor`. Copies the key, so it cannot outlive it.\n"              //
    "\n"                                                                                         //
    "Args:\n"                                                                                    //
    "  key (Aes256GcmKey): The expanded key, copied into the decryptor.\n"                       //
    "  nonce (str | bytes): The 12 nonce bytes the message was sealed under.\n"                  //
    "  capabilities (Capability, optional): Capabilities to set it up with, defaulting to the\n" //
    "    CPU's enabled ones; every method takes its own, as it keeps none.\n"                    //
    "\n"                                                                                         //
    "Example:\n"                                                                                 //
    "  >>> key, nonce = sz.Aes256GcmKey(bytes(32)), bytes(12)\n"                                 //
    "  >>> ciphertext, tag = key.encrypt(b'hello', nonce)\n"                                     //
    "  >>> sz.Aes256GcmDecryptor(key, nonce).decrypt_unverified(ciphertext)\n"                   //
    "  b'hello'";

static char const doc_Aes256GcmDecryptor_associate[] =                                                    //
    "associate(data, *, capabilities=None) -> Aes256GcmDecryptor\n"                                       //
    "\n"                                                                                                  //
    "Absorb bytes that are authenticated but not encrypted, and return self for chaining.\n"              //
    "All associated data must be absorbed before the first message chunk.\n"                              //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  data (str | bytes): The same associated bytes the sender authenticated.\n"                         //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  Aes256GcmDecryptor: The same object, enabling `opened.associate(a).associate(b)`.\n"               //
    "Raises:\n"                                                                                           //
    "  ValueError: If a message chunk came first.\n"                                                      //
    "Example:\n"                                                                                          //
    "  >>> key, nonce = sz.Aes256GcmKey(bytes(32)), bytes(12)\n"                                          //
    "  >>> ciphertext, tag = key.encrypt(b'body', nonce, b'head')\n"                                      //
    "  >>> opened = sz.Aes256GcmDecryptor(key, nonce).associate(b'head')\n"                               //
    "  >>> opened.decrypt_unverified(ciphertext)\n"                                                       //
    "  b'body'";

static char const doc_Aes256GcmDecryptor_decrypt_unverified[] =                                           //
    "decrypt_unverified(data, *, capabilities=None) -> bytes\n"                                           //
    "\n"                                                                                                  //
    "Decrypt one chunk and absorb its ciphertext into the running tag. The bytes returned are\n"          //
    "not yet authenticated: nothing has checked that this ciphertext is genuine, so buffer them\n"        //
    "until `verify()` succeeds rather than acting on them.\n"                                             //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  data (str | bytes): The ciphertext chunk.\n"                                                       //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Returns:\n"                                                                                          //
    "  bytes: The unverified plaintext chunk, as long as `data`.\n"                                       //
    "Raises:\n"                                                                                           //
    "  OverflowError: If the message passes 2**36 - 32 bytes.\n"                                          //
    "Example:\n"                                                                                          //
    "  >>> key, nonce = sz.Aes256GcmKey(bytes(32)), bytes(12)\n"                                          //
    "  >>> ciphertext, tag = key.encrypt(b'hello', nonce)\n"                                              //
    "  >>> opened = sz.Aes256GcmDecryptor(key, nonce)\n"                                                  //
    "  >>> opened.decrypt_unverified(ciphertext)\n"                                                       //
    "  b'hello'";

static char const doc_Aes256GcmDecryptor_verify[] =                                                       //
    "verify(tag, *, capabilities=None) -> None\n"                                                         //
    "\n"                                                                                                  //
    "Check `tag` against everything absorbed so far, in time independent of where it differs.\n"          //
    "\n"                                                                                                  //
    "Args:\n"                                                                                             //
    "  tag (str | bytes): The 16-byte tag to check.\n"                                                    //
    "  capabilities (Capability, optional): Capabilities to run, defaulting to the CPU's enabled ones.\n" //
    "Raises:\n"                                                                                           //
    "  AuthenticationError: If the tag does not match.\n"                                                 //
    "  ValueError: If the tag is not exactly 16 bytes long.\n"                                            //
    "Example:\n"                                                                                          //
    "  >>> key, nonce = sz.Aes256GcmKey(bytes(32)), bytes(12)\n"                                          //
    "  >>> ciphertext, tag = key.encrypt(b'hello', nonce)\n"                                              //
    "  >>> opened = sz.Aes256GcmDecryptor(key, nonce)\n"                                                  //
    "  >>> _ = opened.decrypt_unverified(ciphertext)\n"                                                   //
    "  >>> opened.verify(tag) is None\n"                                                                  //
    "  True";

static PyMethodDef Aes256CtrKey_methods[] = {
    {"xor", (PyCFunction)Aes256CtrKey_xor, STRINGZILLA_METHOD_FLAGS, doc_Aes256CtrKey_xor}, //
    {NULL, NULL, 0, NULL},
};

PyTypeObject *Aes256CtrKeyType;

static PyType_Slot Aes256CtrKeyType_slots[] = {
    {Py_tp_doc, (void *)doc_Aes256CtrKey},         {Py_tp_new, (void *)Aes256CtrKey_new},
    {Py_tp_init, (void *)Aes256CtrKey_init},       {Py_tp_dealloc, (void *)Aes256CtrKey_dealloc},
    {Py_tp_methods, (void *)Aes256CtrKey_methods}, {0, NULL},
};

PyType_Spec Aes256CtrKeyType_spec = {
    .name = "stringzilla.Aes256CtrKey",
    .basicsize = sizeof(Aes256CtrKey),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = Aes256CtrKeyType_slots,
};

static PyMethodDef Aes256GcmKey_methods[] = {
    {"encrypt", (PyCFunction)Aes256GcmKey_encrypt, STRINGZILLA_METHOD_FLAGS, doc_Aes256GcmKey_encrypt}, //
    {"decrypt", (PyCFunction)Aes256GcmKey_decrypt, STRINGZILLA_METHOD_FLAGS, doc_Aes256GcmKey_decrypt}, //
    {NULL, NULL, 0, NULL},
};

PyTypeObject *Aes256GcmKeyType;

static PyType_Slot Aes256GcmKeyType_slots[] = {
    {Py_tp_doc, (void *)doc_Aes256GcmKey},         {Py_tp_new, (void *)Aes256GcmKey_new},
    {Py_tp_init, (void *)Aes256GcmKey_init},       {Py_tp_dealloc, (void *)Aes256GcmKey_dealloc},
    {Py_tp_methods, (void *)Aes256GcmKey_methods}, {0, NULL},
};

PyType_Spec Aes256GcmKeyType_spec = {
    .name = "stringzilla.Aes256GcmKey",
    .basicsize = sizeof(Aes256GcmKey),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = Aes256GcmKeyType_slots,
};

static PyMethodDef Aes256GcmEncryptor_methods[] = {
    {"associate", (PyCFunction)Aes256GcmEncryptor_associate, STRINGZILLA_METHOD_FLAGS,
     doc_Aes256GcmEncryptor_associate},                                                                             //
    {"encrypt", (PyCFunction)Aes256GcmEncryptor_encrypt, STRINGZILLA_METHOD_FLAGS, doc_Aes256GcmEncryptor_encrypt}, //
    {"digest", (PyCFunction)Aes256GcmEncryptor_digest, STRINGZILLA_METHOD_FLAGS, doc_Aes256GcmEncryptor_digest},    //
    {NULL, NULL, 0, NULL},
};

PyTypeObject *Aes256GcmEncryptorType;

static PyType_Slot Aes256GcmEncryptorType_slots[] = {
    {Py_tp_doc, (void *)doc_Aes256GcmEncryptor},         {Py_tp_new, (void *)Aes256GcmEncryptor_new},
    {Py_tp_init, (void *)Aes256GcmEncryptor_init},       {Py_tp_dealloc, (void *)Aes256GcmEncryptor_dealloc},
    {Py_tp_methods, (void *)Aes256GcmEncryptor_methods}, {0, NULL},
};

PyType_Spec Aes256GcmEncryptorType_spec = {
    .name = "stringzilla.Aes256GcmEncryptor",
    .basicsize = sizeof(Aes256GcmEncryptor),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = Aes256GcmEncryptorType_slots,
};

static PyMethodDef Aes256GcmDecryptor_methods[] = {
    {"associate", (PyCFunction)Aes256GcmDecryptor_associate, STRINGZILLA_METHOD_FLAGS,
     doc_Aes256GcmDecryptor_associate}, //
    {"decrypt_unverified", (PyCFunction)Aes256GcmDecryptor_decrypt_unverified, STRINGZILLA_METHOD_FLAGS,
     doc_Aes256GcmDecryptor_decrypt_unverified},                                                                 //
    {"verify", (PyCFunction)Aes256GcmDecryptor_verify, STRINGZILLA_METHOD_FLAGS, doc_Aes256GcmDecryptor_verify}, //
    {NULL, NULL, 0, NULL},
};

PyTypeObject *Aes256GcmDecryptorType;

static PyType_Slot Aes256GcmDecryptorType_slots[] = {
    {Py_tp_doc, (void *)doc_Aes256GcmDecryptor},         {Py_tp_new, (void *)Aes256GcmDecryptor_new},
    {Py_tp_init, (void *)Aes256GcmDecryptor_init},       {Py_tp_dealloc, (void *)Aes256GcmDecryptor_dealloc},
    {Py_tp_methods, (void *)Aes256GcmDecryptor_methods}, {0, NULL},
};

PyType_Spec Aes256GcmDecryptorType_spec = {
    .name = "stringzilla.Aes256GcmDecryptor",
    .basicsize = sizeof(Aes256GcmDecryptor),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = Aes256GcmDecryptorType_slots,
};
