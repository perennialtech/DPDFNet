/* Both 48 kHz graphs share a topology parameterized by DPRNN depth.
 * Offsets below are counts of floats in the bundled weight and state files. */
#include "extended_ops.h"
#include "full_model.h"
#include "worker.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    DEPTH = DPDF_MODEL_SIZE,
    ERB_HISTORY = 481 + 96,
    ERB_BLOCKS = ERB_HISTORY + 3 * 481,
    DF_HISTORY = ERB_BLOCKS + DEPTH * 40 * 64,
    DF_BLOCKS = DF_HISTORY + 3 * 192,
    GRU = DF_BLOCKS + DEPTH * 48 * 64,
    DF_CONV = GRU + 5 * 256,
    MASK = DF_CONV + 5 * 64 * 96,
    COEFS = MASK + 3 * 962,
    SPECTRA = COEFS + 3 * 960
};
_Static_assert(SPECTRA + 5 * 962 == STATE_COUNT, "state layout");

typedef struct {
    float a[64 * 480], b[64 * 480];
} scratch;

typedef struct {
    float spec[962], erb[481], df[192];
    float e0[64 * 480], e1[64 * 160], e2[64 * 80], e3[64 * 40], c0[64 * 96];
    float embeddings[1024], combined[512], coefficients[960], mask[481];
    scratch main;
} workspace;

struct dpdf_model {
    dpdf_block *blocks[2 * DEPTH];
    dpdf_dense *dense[219];
    dpdf_convop *conv[21];
    float weights[7137];
    workspace frame;
    scratch *lane;
    dpdf_worker *worker;
};

int dpdf_model_init_state(float *state) {
    if (!state)
        return -1;
    static const float seeds[] = {
        -3.255730060e+01f, -3.482120130e+01f, -3.885359950e+01f, -3.987860110e+01f, -4.074349980e+01f,
        -4.152640150e+01f, -4.225500110e+01f, -4.240840150e+01f, -4.243099980e+01f, -4.264599990e+01f,
        -4.303350070e+01f, -4.367039870e+01f, -4.457020190e+01f, -4.534949870e+01f, -4.600849910e+01f,
        -4.645550160e+01f, -4.665859990e+01f, -4.653440090e+01f, -4.661550140e+01f, -4.680839920e+01f,
        -4.699290080e+01f, -4.716009900e+01f, -4.725270080e+01f, -4.739220050e+01f, -4.764030080e+01f,
        -4.792409900e+01f, -4.815029910e+01f, -4.830089950e+01f, -4.823009870e+01f, -4.833219910e+01f,
        -4.875600050e+01f, -4.899829860e+01f, -4.893349840e+01f, -4.896620180e+01f, -4.914590070e+01f,
        -4.934199910e+01f, -4.972109990e+01f, -5.001160050e+01f, -4.993849950e+01f, -4.995819850e+01f,
        -5.026300050e+01f, -5.059909820e+01f, -5.069680020e+01f, -5.068019870e+01f, -5.069850160e+01f,
        -5.078480150e+01f, -5.101589970e+01f, -5.120489880e+01f, -5.116350170e+01f, -5.111429980e+01f,
        -5.122529980e+01f, -5.135869980e+01f, -5.146379850e+01f, -5.162490080e+01f, -5.169590000e+01f,
        -5.164210130e+01f, -5.178960040e+01f, -5.210390090e+01f, -5.222280120e+01f, -5.224489970e+01f,
        -5.237480160e+01f, -5.248329930e+01f, -5.264279940e+01f, -5.283359910e+01f, -5.292459870e+01f,
        -5.295679860e+01f, -5.301660160e+01f, -5.309360120e+01f, -5.322309880e+01f, -5.332199860e+01f,
        -5.329190060e+01f, -5.325980000e+01f, -5.332509990e+01f, -5.340570070e+01f, -5.343460080e+01f,
        -5.347010040e+01f, -5.350490190e+01f, -5.354460140e+01f, -5.362799840e+01f, -5.373210140e+01f,
        -5.385630040e+01f, -5.392119980e+01f, -5.398469920e+01f, -5.404309840e+01f, -5.421670150e+01f,
        -5.440159990e+01f, -5.448960110e+01f, -5.458480070e+01f, -5.466389850e+01f, -5.476240160e+01f,
        -5.493579860e+01f, -5.511970140e+01f, -5.522750090e+01f, -5.531560130e+01f, -5.541650010e+01f,
        -5.553990170e+01f, -5.567639920e+01f, -5.573949810e+01f, -5.574769970e+01f, -5.584790040e+01f,
        -5.597439960e+01f, -5.604299930e+01f, -5.608599850e+01f, -5.616400150e+01f, -5.623630140e+01f,
        -5.626279830e+01f, -5.637780000e+01f, -5.647600170e+01f, -5.651160050e+01f, -5.656530000e+01f,
        -5.666139980e+01f, -5.670719910e+01f, -5.674629970e+01f, -5.683409880e+01f, -5.687200160e+01f,
        -5.691469960e+01f, -5.698649980e+01f, -5.701850130e+01f, -5.700880050e+01f, -5.704219820e+01f,
        -5.710570140e+01f, -5.715739820e+01f, -5.719390110e+01f, -5.720759960e+01f, -5.721340180e+01f,
        -5.722740170e+01f, -5.727439880e+01f, -5.731800080e+01f, -5.727980040e+01f, -5.731230160e+01f,
        -5.734249880e+01f, -5.730120090e+01f, -5.727339940e+01f, -5.728369900e+01f, -5.729240040e+01f,
        -5.724810030e+01f, -5.723239900e+01f, -5.728530120e+01f, -5.728010180e+01f, -5.722750090e+01f,
        -5.722409820e+01f, -5.722669980e+01f, -5.722230150e+01f, -5.722990040e+01f, -5.722129820e+01f,
        -5.719350050e+01f, -5.721670150e+01f, -5.726940160e+01f, -5.726919940e+01f, -5.723590090e+01f,
        -5.726610180e+01f, -5.728319930e+01f, -5.728450010e+01f, -5.729230120e+01f, -5.730020140e+01f,
        -5.730820080e+01f, -5.729769900e+01f, -5.734809880e+01f, -5.736890030e+01f, -5.736399840e+01f,
        -5.737570190e+01f, -5.742319870e+01f, -5.744380190e+01f, -5.746170040e+01f, -5.751470180e+01f,
        -5.752939990e+01f, -5.750809860e+01f, -5.753829960e+01f, -5.759320070e+01f, -5.756710050e+01f,
        -5.755149840e+01f, -5.755810170e+01f, -5.756309890e+01f, -5.755149840e+01f, -5.755550000e+01f,
        -5.759379960e+01f, -5.760459900e+01f, -5.760499950e+01f, -5.761769870e+01f, -5.762360000e+01f,
        -5.763219830e+01f, -5.765570070e+01f, -5.770249940e+01f, -5.773369980e+01f, -5.776789860e+01f,
        -5.782099910e+01f, -5.785950090e+01f, -5.786399840e+01f, -5.788800050e+01f, -5.792670060e+01f,
        -5.797140120e+01f, -5.799950030e+01f, -5.801649860e+01f, -5.803810120e+01f, -5.807199860e+01f,
        -5.811550140e+01f, -5.815250020e+01f, -5.815380100e+01f, -5.817530060e+01f, -5.820769880e+01f,
        -5.822779850e+01f, -5.823619840e+01f, -5.822090150e+01f, -5.820600130e+01f, -5.822959900e+01f,
        -5.827280040e+01f, -5.830939870e+01f, -5.835060120e+01f, -5.838130190e+01f, -5.841400150e+01f,
        -5.844459920e+01f, -5.844969940e+01f, -5.847209930e+01f, -5.849720000e+01f, -5.852529910e+01f,
        -5.853010180e+01f, -5.853279880e+01f, -5.856269840e+01f, -5.859600070e+01f, -5.862329860e+01f,
        -5.866040040e+01f, -5.871720120e+01f, -5.877059940e+01f, -5.882090000e+01f, -5.888389970e+01f,
        -5.894350050e+01f, -5.900270080e+01f, -5.906259920e+01f, -5.912400050e+01f, -5.920679860e+01f,
        -5.927830120e+01f, -5.933700180e+01f, -5.940019990e+01f, -5.943170170e+01f, -5.947299960e+01f,
        -5.948500060e+01f, -5.952190020e+01f, -5.956620030e+01f, -5.953979870e+01f, -5.953870010e+01f,
        -5.958819960e+01f, -5.961190030e+01f, -5.960490040e+01f, -5.960749820e+01f, -5.965200040e+01f,
        -5.967649840e+01f, -5.969480130e+01f, -5.973260120e+01f, -5.979669950e+01f, -5.984989930e+01f,
        -5.990530010e+01f, -5.993880080e+01f, -6.002289960e+01f, -6.009280010e+01f, -6.012379840e+01f,
        -6.016920090e+01f, -6.026150130e+01f, -6.031489940e+01f, -6.034109880e+01f, -6.040969850e+01f,
        -6.048450090e+01f, -6.050070190e+01f, -6.053969960e+01f, -6.060910030e+01f, -6.065589900e+01f,
        -6.069680020e+01f, -6.074229810e+01f, -6.081420140e+01f, -6.086429980e+01f, -6.090900040e+01f,
        -6.093420030e+01f, -6.097539900e+01f, -6.101660160e+01f, -6.104439930e+01f, -6.108890150e+01f,
        -6.114989850e+01f, -6.118109890e+01f, -6.123339840e+01f, -6.127790070e+01f, -6.131230160e+01f,
        -6.137279890e+01f, -6.143560030e+01f, -6.146210100e+01f, -6.152220150e+01f, -6.158750150e+01f,
        -6.163259890e+01f, -6.165330120e+01f, -6.172399900e+01f, -6.176530080e+01f, -6.178250120e+01f,
        -6.183269880e+01f, -6.187229920e+01f, -6.190879820e+01f, -6.191669850e+01f, -6.193619920e+01f,
        -6.200170140e+01f, -6.204579930e+01f, -6.206549840e+01f, -6.208330150e+01f, -6.211800000e+01f,
        -6.213460160e+01f, -6.216099930e+01f, -6.216849900e+01f, -6.221730040e+01f, -6.227159880e+01f,
        -6.230360030e+01f, -6.234120180e+01f, -6.238410190e+01f, -6.243180080e+01f, -6.247399900e+01f,
        -6.251710130e+01f, -6.254570010e+01f, -6.252019880e+01f, -6.262770080e+01f, -6.271080020e+01f,
        -6.277370070e+01f, -6.284140010e+01f, -6.289110180e+01f, -6.293690110e+01f, -6.297219850e+01f,
        -6.299660110e+01f, -6.302759930e+01f, -6.308919910e+01f, -6.314910130e+01f, -6.317470170e+01f,
        -6.322639850e+01f, -6.327709960e+01f, -6.329669950e+01f, -6.330730060e+01f, -6.334859850e+01f,
        -6.339130020e+01f, -6.343140030e+01f, -6.346030040e+01f, -6.348440170e+01f, -6.354159930e+01f,
        -6.359439850e+01f, -6.362289810e+01f, -6.365850070e+01f, -6.370600130e+01f, -6.373580170e+01f,
        -6.376449970e+01f, -6.379700090e+01f, -6.382619860e+01f, -6.386320110e+01f, -6.390719990e+01f,
        -6.394060130e+01f, -6.399340060e+01f, -6.405889890e+01f, -6.409159850e+01f, -6.412809750e+01f,
        -6.418370060e+01f, -6.423629760e+01f, -6.427700040e+01f, -6.429340360e+01f, -6.432250210e+01f,
        -6.438680270e+01f, -6.442340090e+01f, -6.445729830e+01f, -6.449720000e+01f, -6.455509950e+01f,
        -6.458679960e+01f, -6.462329860e+01f, -6.468479920e+01f, -6.472989650e+01f, -6.475499730e+01f,
        -6.481060030e+01f, -6.488520050e+01f, -6.495670320e+01f, -6.503600310e+01f, -6.509449770e+01f,
        -6.517310330e+01f, -6.524440000e+01f, -6.528549960e+01f, -6.532309720e+01f, -6.537650300e+01f,
        -6.544670100e+01f, -6.551000210e+01f, -6.558360290e+01f, -6.567430110e+01f, -6.576110080e+01f,
        -6.583540340e+01f, -6.589350130e+01f, -6.597609710e+01f, -6.605449680e+01f, -6.612439730e+01f,
        -6.619699860e+01f, -6.628739930e+01f, -6.636710360e+01f, -6.642530060e+01f, -6.649880220e+01f,
        -6.658219910e+01f, -6.666470340e+01f, -6.675980380e+01f, -6.684429930e+01f, -6.694590000e+01f,
        -6.702040100e+01f, -6.710240170e+01f, -6.719039920e+01f, -6.728900150e+01f, -6.739199830e+01f,
        -6.749900050e+01f, -6.765599820e+01f, -6.779119870e+01f, -6.788710020e+01f, -6.799990080e+01f,
        -6.812190250e+01f, -6.820429990e+01f, -6.829329680e+01f, -6.838259890e+01f, -6.848110200e+01f,
        -6.860070040e+01f, -6.871189880e+01f, -6.882209780e+01f, -6.893019870e+01f, -6.904930110e+01f,
        -6.917500310e+01f, -6.927709960e+01f, -6.938439940e+01f, -6.949900050e+01f, -6.960359950e+01f,
        -6.971360020e+01f, -6.983860020e+01f, -6.995230100e+01f, -7.006279750e+01f, -7.017459870e+01f,
        -7.029019930e+01f, -7.039779660e+01f, -7.047959900e+01f, -7.053350070e+01f, -7.051889800e+01f,
        -7.042410280e+01f, -7.028119660e+01f, -7.010929870e+01f, -7.005100250e+01f, -7.019930270e+01f,
        -7.034909820e+01f, -7.050810240e+01f, -7.074759670e+01f, -7.100360110e+01f, -7.124590300e+01f,
        -7.150720210e+01f, -7.170310210e+01f, -7.190480040e+01f, -7.214790340e+01f, -7.233010100e+01f,
        -7.260340120e+01f, -7.284380340e+01f, -7.321559910e+01f, -7.358529660e+01f, -7.376249690e+01f,
        -7.406390380e+01f, -7.450640110e+01f, -7.493599700e+01f, -7.537419890e+01f, -7.577629850e+01f,
        -7.612460330e+01f, -7.646240230e+01f, -7.677649690e+01f, -7.713169860e+01f, -7.751899720e+01f,
        -7.789540100e+01f, -7.826059720e+01f, -7.868479920e+01f, -7.914749910e+01f, -7.963269810e+01f,
        -8.012509920e+01f, -8.062120060e+01f, -8.117849730e+01f, -8.178389740e+01f, -8.239600370e+01f,
        -8.301650240e+01f, -8.364279940e+01f, -8.426439670e+01f, -8.494170380e+01f, -8.566929630e+01f,
        -8.630480190e+01f, -8.688849640e+01f, -8.750309750e+01f, -8.815440370e+01f, -8.877860260e+01f,
        -9.018599700e+01f, 4.784400110e-03f,  2.314500050e-03f,  1.138100050e-03f,  1.340999970e-03f,
        1.628399940e-03f,  1.360100000e-03f,  1.059900040e-03f,  1.085100000e-03f,  1.190399980e-03f,
        1.174799980e-03f,  1.115800000e-03f,  9.994399730e-04f,  8.141699950e-04f,  6.705300180e-04f,
        5.537099790e-04f,  4.880499910e-04f,  4.480500070e-04f,  4.490200080e-04f,  4.436699960e-04f,
        4.129800070e-04f,  3.924200140e-04f,  3.854900130e-04f,  3.875000110e-04f,  3.864399910e-04f,
        3.654600000e-04f,  3.396199900e-04f,  3.168300030e-04f,  3.044799960e-04f,  3.070799870e-04f,
        2.974699890e-04f,  2.656900030e-04f,  2.422900000e-04f,  2.416799980e-04f,  2.399899970e-04f,
        2.273900030e-04f,  2.120800050e-04f,  1.891099960e-04f,  1.726100020e-04f,  1.751800010e-04f,
        1.715999970e-04f,  1.555299970e-04f,  1.425100050e-04f,  1.375199940e-04f,  1.357699950e-04f,
        1.379900060e-04f,  1.361199970e-04f,  1.277400010e-04f,  1.231299980e-04f,  1.249299970e-04f,
        1.258300040e-04f,  1.215000010e-04f,  1.166700020e-04f,  1.121899990e-04f,  1.079299980e-04f,
        1.079599970e-04f,  1.101899980e-04f,  1.053300000e-04f,  9.507399950e-05f,  9.116000000e-05f,
        9.167000100e-05f,  8.826099660e-05f,  8.542399880e-05f,  8.125099700e-05f,  7.653699870e-05f,
        7.536799970e-05f,  7.462099890e-05f,  7.329400250e-05f,  7.225800070e-05f,  7.084300160e-05f,
        6.935500280e-05f,  6.945500350e-05f,  7.049700070e-05f,  6.970899990e-05f,  6.811400090e-05f,
        6.921699970e-05f,  6.902399760e-05f,  6.772400230e-05f,  6.778499660e-05f,  6.771500190e-05f,
        6.665400000e-05f,  6.415299870e-05f,  6.238999780e-05f,  6.197299810e-05f,  6.169900010e-05f,
        6.042799940e-05f,  5.866100040e-05f,  5.728700130e-05f,  5.586200130e-05f,  5.536300160e-05f,
        5.470199900e-05f,  5.288900140e-05f,  4.961900050e-05f,  4.831399930e-05f,  4.776599960e-05f,
        4.663299840e-05f,  4.595800060e-05f};
    _Static_assert(sizeof(seeds) == ERB_HISTORY * sizeof(float), "normalization seeds");
    memset(state, 0, STATE_COUNT * sizeof(float));
    memcpy(state, seeds, sizeof(seeds));
    return 0;
}

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

void dpdf_model_destroy(dpdf_model *m) {
    if (!m)
        return;
    dpdf_worker_destroy(m->worker);
    free(m->lane);
    for (size_t i = 0; i < COUNT(m->blocks); ++i)
        dpdf_destroy(m->blocks[i]);
    for (size_t i = 0; i < COUNT(m->dense); ++i)
        dpdf_dense_destroy(m->dense[i]);
    for (size_t i = 0; i < COUNT(m->conv); ++i)
        dpdf_convop_destroy(m->conv[i]);
    free(m);
}

size_t dpdf_model_owned_bytes(const dpdf_model *m) {
    if (!m)
        return 0;
    size_t bytes = sizeof(*m);
    if (m->lane)
        bytes += sizeof(*m->lane);
    if (m->worker)
        bytes += dpdf_worker_bytes();
    for (size_t i = 0; i < COUNT(m->blocks); ++i)
        bytes += dpdf_block_bytes(m->blocks[i]);
    for (size_t i = 0; i < COUNT(m->dense); ++i)
        bytes += dpdf_dense_bytes(m->dense[i]);
    for (size_t i = 0; i < COUNT(m->conv); ++i)
        bytes += dpdf_convop_bytes(m->conv[i]);
    return bytes;
}

dpdf_model *dpdf_model_create(const float *w, size_t count, unsigned flags) {
    if (!w || count != WEIGHT_COUNT || !dpdf_has_avx2() ||
        (flags & ~(DPDF_MODEL_LANES | DPDF_MODEL_WORKER)) || flags == DPDF_MODEL_WORKER)
        return NULL;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(w[i]))
            return NULL;
    dpdf_model *m = calloc(1, sizeof(*m));
    if (!m)
        return NULL;
    static const struct {
        int dst, src, n;
    } copies[] = {
        {0, 0, 1},           {8, 8, 1},           {16, 42320, 512},
        {528, 91984, 512},   {1040, 108880, 256}, {1296, 118864, 512},
        {1808, 127568, 256}, {2064, 139088, 512}, {2576, 181904, 2560},
        {5136, 202448, 256}, {5392, 213968, 256}, {5648, 229584, 960},
        {6608, 232432, 1},   {6616, 232440, 1},   {6624, 232448, 1},
        {6632, 232456, 1},   {6640, 232464, 1},   {6648, 232472, 481},
        {7136, 232960, 1},
    };
    for (size_t i = 0; i < COUNT(copies); ++i)
        memcpy(m->weights + copies[i].dst, w + copies[i].src, copies[i].n * sizeof(float));

    /* Two 64x64 projections separate the two banks of recurrent weights. */
    enum {
        df_proj = 245256 + DEPTH * DPDF_WEIGHT_FLOATS,
        df_blocks = df_proj + 8192,
        tail = df_blocks + DEPTH * DPDF_WEIGHT_FLOATS
    };
    for (int i = 0; i < 2 * DEPTH; ++i) {
        int offset = i < DEPTH ? 245256 : df_blocks;
        m->blocks[i] = dpdf_create_int8(i < DEPTH ? 40 : 48, w + offset + (i % DEPTH) * DPDF_WEIGHT_FLOATS,
                                        DPDF_WEIGHT_FLOATS, 1e-5f, 1e-5f);
        if (!m->blocks[i])
            goto fail;
    }
    static const struct {
        int groups, k, n, weights, bias;
    } layers[] = {
        {1, 64, 64, 232968, 231184},           /* 0 */
        {1, 64, 64, 237064, 231248},           /* 1 */
        {1, 64, 64, 241160, 231312},           /* 2 */
        {1, 64, 64, df_proj + 0, 231376},      /* 3 */
        {1, 64, 64, df_proj + 4096, 231440},   /* 4 */
        {32, 96, 16, 42832, tail + 0},         /* 5 */
        {32, 80, 16, 1360, tail + 16},         /* 37 */
        {16, 64, 16, 92496, tail + 32},        /* 69 */
        {1, 256, 768, tail + 48, 109136},      /* 85 */
        {1, 256, 768, tail + 196656, 109904},  /* 86 */
        {16, 16, 32, 110672, tail + 393264},   /* 87 */
        {16, 32, 16, 119376, tail + 393296},   /* 103 */
        {1, 256, 768, tail + 393312, 127824},  /* 119 */
        {1, 256, 768, tail + 589920, 128592},  /* 120 */
        {1, 256, 768, tail + 786528, 129360},  /* 121 */
        {1, 256, 768, tail + 983136, 130128},  /* 122 */
        {16, 16, 32, 130896, tail + 1179744},  /* 123 */
        {32, 16, 80, 140944, tail + 1179776},  /* 139 */
        {1, 64, 64, tail + 1179856, 231632},   /* 171 */
        {1, 64, 64, tail + 1183952, 231824},   /* 172 */
        {1, 64, 64, tail + 1188048, 232016},   /* 173 */
        {8, 64, 32, 186064, tail + 1192144},   /* 174 */
        {1, 256, 768, tail + 1192176, 202704}, /* 182 */
        {1, 256, 768, tail + 1388784, 203472}, /* 183 */
        {1, 256, 768, tail + 1585392, 204240}, /* 184 */
        {1, 256, 768, tail + 1782000, 205008}, /* 185 */
        {16, 32, 16, 205776, tail + 1978608},  /* 186 */
        {1, 10, 10, tail + 1978624, 232408},   /* 202 */
        {16, 16, 60, 214224, tail + 1978728},  /* 203 */
    };
    int index = 0;
    for (size_t i = 0; i < COUNT(layers); ++i) {
        int k = layers[i].k, n = layers[i].n;
        for (int g = 0; g < layers[i].groups; ++g) {
            m->dense[index] = dpdf_dense_create(w + layers[i].weights + g * k * n, w + layers[i].bias, k, n,
                                                n == 768 ? 64 : 0);
            if (!m->dense[index++])
                goto fail;
        }
    }
    m->conv[0] = dpdf_convop_create(w + 230544, w + 231120, 1, 3, 480, 64, 1, 480, 3, 3, 1, 1, 0, 1, 1);
    m->conv[1] = dpdf_convop_create(w + 16, NULL, 64, 1, 480, 64, 1, 160, 1, 3, 1, 3, 0, 1, 64);
    m->conv[2] = dpdf_convop_create(w + 208, NULL, 64, 1, 160, 64, 1, 80, 1, 3, 1, 2, 0, 1, 64);
    m->conv[3] = dpdf_convop_create(w + 400, NULL, 64, 1, 80, 64, 1, 40, 1, 3, 1, 2, 0, 1, 64);
    m->conv[4] = dpdf_convop_create(w + 592, NULL, 1, 3, 96, 32, 1, 96, 3, 3, 1, 1, 0, 1, 1);
    m->conv[5] = dpdf_convop_create(w + 880, NULL, 1, 3, 96, 32, 1, 96, 3, 3, 1, 1, 0, 1, 1);
    m->conv[6] = dpdf_convop_create(w + 1168, NULL, 64, 1, 96, 64, 1, 48, 1, 3, 1, 2, 0, 1, 64);
    m->conv[7] = dpdf_convop_create(w + 231504, w + 231568, 64, 1, 40, 64, 1, 40, 1, 1, 1, 1, 0, 0, 64);
    m->conv[8] = dpdf_convop_create(w + 139600, NULL, 64, 1, 40, 64, 1, 40, 1, 3, 1, 1, 0, 1, 64);
    m->conv[9] = dpdf_convop_create(w + 139792, NULL, 64, 1, 40, 64, 1, 40, 1, 3, 1, 1, 0, 1, 64);
    m->conv[10] = dpdf_convop_create(w + 231696, w + 231760, 64, 1, 80, 64, 1, 80, 1, 1, 1, 1, 0, 0, 64);
    m->conv[11] = dpdf_convop_create(w + 139984, NULL, 64, 1, 80, 64, 1, 80, 1, 3, 1, 1, 0, 1, 64);
    m->conv[12] = dpdf_convop_create(w + 140176, NULL, 64, 1, 80, 64, 1, 80, 1, 3, 1, 1, 0, 1, 64);
    m->conv[13] = dpdf_convop_create(w + 231888, w + 231952, 64, 1, 160, 64, 1, 160, 1, 1, 1, 1, 0, 0, 64);
    m->conv[14] = dpdf_convop_create(w + 140368, NULL, 64, 1, 160, 64, 1, 160, 1, 3, 1, 1, 0, 1, 64);
    m->conv[15] = dpdf_convop_create(w + 140560, NULL, 64, 1, 160, 64, 1, 160, 1, 3, 1, 1, 0, 1, 64);
    m->conv[16] = dpdf_convop_create(w + 140752, NULL, 64, 1, 160, 64, 1, 160, 1, 3, 1, 1, 0, 1, 64);
    m->conv[17] = dpdf_convop_create(w + 232080, w + 232144, 64, 1, 480, 64, 1, 480, 1, 1, 1, 1, 0, 0, 64);
    m->conv[18] = dpdf_convop_create(w + 232208, w + 232400, 64, 1, 480, 1, 1, 480, 1, 3, 1, 1, 0, 1, 1);
    m->conv[19] = dpdf_convop_create(w + 184464, NULL, 32, 5, 96, 5, 1, 96, 5, 1, 1, 1, 0, 0, 1);
    m->conv[20] = dpdf_convop_create(w + 185264, NULL, 32, 5, 96, 5, 1, 96, 5, 1, 1, 1, 0, 0, 1);
    for (size_t i = 0; i < COUNT(m->conv); ++i)
        if (!m->conv[i])
            goto fail;
    if (flags & DPDF_MODEL_LANES) {
        m->lane = malloc(sizeof(scratch));
        if (!m->lane)
            goto fail;
    }
    if (flags & DPDF_MODEL_WORKER) {
        m->worker = dpdf_worker_create();
        if (!m->worker)
            goto fail;
    }
    return m;
fail:
    dpdf_model_destroy(m);
    return NULL;
}

void dpdf_model_pause(dpdf_model *m, int hops) {
    if (m->worker)
        dpdf_worker_pause(m->worker, hops);
}
static void poison(void *p, size_t bytes, uint32_t seed) {
    for (size_t i = 0; i < bytes; i += sizeof(float)) {
        seed = seed * 1664525u + 1013904223u;
        uint32_t bits = 0x7fc00000u | (seed >> 10);
        memcpy((char *)p + i, &bits, sizeof(bits));
    }
}
void dpdf_model_scramble(dpdf_model *m, uint32_t seed) {
    poison(&m->frame, sizeof(m->frame), seed);
    if (m->lane)
        poison(m->lane, sizeof(*m->lane), ~seed);
}

typedef struct {
    dpdf_model *m;
    const float *in;
    float *out;
    scratch *df;
} hop;

static float *shift(hop *h, int offset, int frames, int width) {
    float *history = h->out + offset;
    memmove(history, h->in + offset + width, (frames - 1) * width * sizeof(float));
    return history + (frames - 1) * width;
}

static void grouped(dpdf_model *m, int first, int groups, int k, int n, const float *x, float *y) {
    for (int g = 0; g < groups; ++g)
        dpdf_dense_run(m->dense[first + g], x + g * k, y + g * n, 1);
}

static void project(dpdf_model *m, int first, int groups, int k, int n, const float *x, float *y, int bias) {
    grouped(m, first, groups, k, n, x, y);
    for (int i = 0; i < groups * n; ++i) {
        float v = y[i] + m->weights[bias + i];
        y[i] = v > 0 ? v : 0.0f;
    }
}

static float *gru(hop *h, int layer, int index, const float *x) {
    float a[768], b[768];
    int offset = GRU + index * 256;
    dpdf_dense_run(h->m->dense[layer], x, a, 1);
    dpdf_dense_run(h->m->dense[layer + 1], h->in + offset, b, 1);
    dpdf_generated_gru256_fused(a, b, h->in + offset, h->out + offset);
    return h->out + offset;
}

/* Keep features frequency-major between blocks and into the embedding.
 * The first input is the skip connection, so ping-pong only in scratch. */
static int encode(hop *h, scratch *s, const float *x, int bins, int block, int state, int dense, int bias,
                  float *embedding) {
    for (int i = 0; i < DEPTH; ++i) {
        float *y = i % 2 ? s->b : s->a;
        unsigned layout = DPDF_OUTPUT_FREQ_MAJOR | (i ? DPDF_INPUT_FREQ_MAJOR : 0);
        if (dpdf_process_layout(h->m->blocks[block + i], x, h->in + state, y, h->out + state, layout))
            return -1;
        state += bins * 64;
        x = y;
    }
    project(h->m, dense, 32, bins * 2, 16, x, embedding, bias);
    return 0;
}

static int erb_encoder(void *p) {
    hop *h = p;
    dpdf_model *m = h->m;
    workspace *f = &m->frame;
    float *x = f->main.a;
    memcpy(shift(h, ERB_HISTORY, 3, 481), f->erb, sizeof(f->erb));
    for (int t = 0; t < 3; ++t)
        memcpy(x + t * 480, h->out + ERB_HISTORY + t * 481, 480 * sizeof(float));
    dpdf_convop_run(m->conv[0], x, f->e0);
    for (int i = 0; i < 64 * 480; ++i)
        f->e0[i] = f->e0[i] > 0 ? f->e0[i] : 0.0f;
    float *features[] = {f->e0, f->e1, f->e2, f->e3};
    for (int i = 0; i < 3; ++i) {
        float *y = features[i + 1];
        dpdf_convop_run(m->conv[i + 1], features[i], y);
        if (dpdf_dense_cm_run(m->dense[i], (const float *const[]){y}, 1, 160 >> i, y, 1))
            return -1;
    }
    return encode(h, &f->main, f->e3, 40, 0, ERB_BLOCKS, 37, 16, f->embeddings);
}

static int df_encoder(void *p) {
    hop *h = p;
    dpdf_model *m = h->m;
    workspace *f = &m->frame;
    float *a = h->df->a, *b = h->df->b;
    memcpy(shift(h, DF_HISTORY, 3, 192), f->df, sizeof(f->df));
    for (int c = 0; c < 2; ++c) {
        for (int t = 0; t < 3; ++t)
            memcpy(a + t * 96, h->out + DF_HISTORY + t * 192 + c * 96, 96 * sizeof(float));
        dpdf_convop_run(m->conv[4 + c], a, f->c0 + c * 32 * 96);
    }
    if (dpdf_dense_cm_run(m->dense[3], (const float *const[]){f->c0}, 1, 96, f->c0, 1))
        return -1;
    dpdf_convop_run(m->conv[6], f->c0, a);
    if (dpdf_dense_cm_run(m->dense[4], (const float *const[]){a}, 1, 48, b, 1))
        return -1;
    return encode(h, h->df, b, 48, DEPTH, DF_BLOCKS, 5, 528, f->embeddings + 512);
}

static int erb_decoder(void *p) {
    hop *h = p;
    dpdf_model *m = h->m;
    workspace *f = &m->frame;
    float *a = f->main.a, *b = f->main.b;
    project(m, 103, 16, 32, 16, f->combined, a, 1808);
    float *hidden = gru(h, 119, 1, a);
    hidden = gru(h, 121, 2, hidden);
    project(m, 123, 16, 16, 32, hidden, b, 2064);
    project(m, 139, 32, 16, 80, b, a, 2576);
    dpdf_transpose_avx2(a, b, 40, 64, 0);

    /* The pointwise kernel reads every piece before writing back to b. */
    const float *skip[] = {f->e3, f->e2, f->e1, f->e0};
    const int widths[] = {40, 80, 160, 480};
    const int conv[] = {7, 10, 13, 17};
    for (int stage = 0; stage < 4; ++stage) {
        int n = widths[stage] * 64;
        dpdf_convop_run(m->conv[conv[stage]], skip[stage], a);
        for (int i = 0; i < n; ++i)
            a[i] = (a[i] > 0 ? a[i] : 0.0f) + b[i];
        if (stage == 3)
            break;
        int count = widths[stage + 1] / widths[stage];
        const float *pieces[3];
        for (int j = 0; j < count; ++j) {
            dpdf_convop_run(m->conv[conv[stage] + 1 + j], a, b + j * n);
            pieces[j] = b + j * n;
        }
        if (dpdf_dense_cm_run(m->dense[171 + stage], pieces, count, widths[stage], b, 1))
            return -1;
    }
    dpdf_convop_run(m->conv[18], a, f->mask);
    for (int i = 0; i < 480; ++i)
        f->mask[i] = 1.0f / (1.0f + expf(-f->mask[i]));
    f->mask[480] = f->mask[478];
    memcpy(shift(h, MASK, 3, 962), f->spec, sizeof(f->spec));
    for (int i = 0; i < 962; ++i)
        f->spec[i] = h->out[MASK + i] * f->mask[i / 2];
    return 0;
}

static int df_decoder(void *p) {
    hop *h = p;
    dpdf_model *m = h->m;
    workspace *f = &m->frame;
    float *a = h->df->a, *b = h->df->b;
    project(m, 174, 8, 64, 32, f->combined, a, 5136);
    float *hidden = gru(h, 182, 3, a);
    hidden = gru(h, 184, 4, hidden);
    grouped(m, 186, 16, 32, 16, f->combined, b);
    for (int i = 0; i < 256; ++i)
        b[i] = hidden[i] + (b[i] + m->weights[5392 + i]);
    grouped(m, 203, 16, 16, 60, b, f->coefficients);

    memcpy(shift(h, DF_CONV, 5, 64 * 96), f->c0, sizeof(f->c0));
    for (int c = 0; c < 64; ++c)
        for (int t = 0; t < 5; ++t)
            memcpy(a + (c * 5 + t) * 96, h->out + DF_CONV + (t * 64 + c) * 96, 96 * sizeof(float));
    dpdf_convop_run(m->conv[19], a, b);
    dpdf_convop_run(m->conv[20], a + 32 * 5 * 96, b + 480);
    dpdf_transpose_avx2(b, a, 10, 96, 0);
    dpdf_dense_run(m->dense[202], a, b, 96);
    for (int i = 0; i < 960; ++i)
        f->coefficients[i] = tanhf(f->coefficients[i] + m->weights[5648 + i]) + (b[i] > 0 ? b[i] : 0.0f);
    return 0;
}

/* Post the shorter branch. A late helper leaves its task for join to run. */
static int branches(hop *h, dpdf_worker *worker, dpdf_task helper, dpdf_task own, int last) {
    if (!worker)
        return own(h) || helper(h);
    dpdf_worker_post(worker, helper, h);
    if (last)
        dpdf_worker_end(worker);
    int failed = own(h);
    return dpdf_worker_join(worker) || failed;
}

int dpdf_model_process(dpdf_model *m, const float *spec, const float *state_in, float *spec_out,
                       float *state_out) {
    if (!m || !spec || !state_in || !spec_out || !state_out)
        return -1;
    workspace *f = &m->frame;
    dpdf_worker *worker = m->worker;
    scratch *df = m->lane;
    if (worker && !dpdf_worker_begin(worker)) {
        worker = NULL;
        df = NULL;
    }
    hop h = {m, state_in, state_out, df ? df : &f->main};
    const float *w = m->weights;
    for (int i = 0; i < 962; ++i)
        f->spec[i] = spec[i] * w[0];
    for (int i = 0; i < 481; ++i) {
        float re = f->spec[2 * i], im = f->spec[2 * i + 1];
        float mag = sqrtf((0.0f + re * re) + im * im);
        float db = logf(mag + w[6608]) / w[6616] * w[6624];
        state_out[i] = state_in[i] * w[6632] + db * w[6640];
        f->erb[i] = (db - state_out[i]) / w[6648 + i];
        if (i < 96) {
            state_out[481 + i] = state_in[481 + i] * w[6632] + mag * w[6640];
            float denom = sqrtf(state_out[481 + i] + w[7136]);
            f->df[i] = re / denom;
            f->df[96 + i] = im / denom;
        }
    }
    int failed = DEPTH == 2 ? branches(&h, worker, df_encoder, erb_encoder, 0)
                            : branches(&h, worker, erb_encoder, df_encoder, 0);
    if (!failed) {
        project(m, 69, 16, 64, 16, f->embeddings, f->main.a, 1040);
        float *hidden = gru(&h, 85, 0, f->main.a);
        project(m, 87, 16, 16, 32, hidden, f->combined, 1296);
        failed = branches(&h, worker, df_decoder, erb_decoder, 1);
    }
    if (failed && worker)
        dpdf_worker_end(worker);
    if (failed)
        return -1;

    float *next = shift(&h, COEFS, 3, 960);
    for (int t = 0; t < 5; ++t)
        for (int j = 0; j < 96; ++j)
            memcpy(next + 2 * (t * 96 + j), f->coefficients + 2 * (j * 5 + t), 2 * sizeof(float));
    memcpy(shift(&h, SPECTRA, 5, 962), f->spec, sizeof(f->spec));

    /* Sum each product independently before combining real and imaginary
     * parts. Changing the reduction order changes subsequent audio. */
    for (int j = 0; j < 96; ++j) {
        float rr = 0, ii = 0, ri = 0, ir = 0;
        for (int t = 0; t < 5; ++t) {
            const float *x = state_out + SPECTRA + 2 * (t * 481 + j);
            const float *c = state_out + COEFS + 2 * (t * 96 + j);
            rr += x[0] * c[0];
            ii += x[1] * c[1];
            ri += x[0] * c[1];
            ir += x[1] * c[0];
        }
        spec_out[2 * j] = (rr - ii) * w[8];
        spec_out[2 * j + 1] = (ri + ir) * w[8];
    }
    for (int i = 192; i < 962; ++i)
        spec_out[i] = state_out[SPECTRA + 2 * 962 + i] * w[8];
    return 0;
}
