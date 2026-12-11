#include "Arduino_BMI270_BMM150.h"
#include <Wire.h>

// 1 = Binário 18 bytes (recomendado para 400 Hz)
// 0 = CSV compacto para debug no Serial Monitor
#define USE_BINARY_OUTPUT 1

// Endereço I2C padrão do BMI270 no Nano 33 BLE Rev2 (0x68)
static constexpr uint8_t BMI270_ADDR       = BMI2_I2C_PRIM_ADDR;
static constexpr uint8_t REG_STATUS        = 0x03; // bit 7: drdy_acc, bit 6: drdy_gyr
static constexpr uint8_t BURST_LEN         = 21;   // 0x03 até 0x17 inclusive
static constexpr uint8_t DRDY_ACC_GYR_MASK = 0xC0;

// Fatores de escala (Accel ±4g, Gyro ±2000 dps)
static constexpr float ACC_SCALE = 4.0f / 32768.0f;
static constexpr float GYR_SCALE = 2000.0f / 32768.0f;

// Pacote binário de 18 bytes sem padding
struct __attribute__((packed)) ImuPacket {
  uint16_t header; // 0xAA55 para sincronismo no receptor
  uint32_t ts_us;  // micros() do cristal do MCU
  int16_t  ax, ay, az;
  int16_t  gx, gy, gz;
};

class FastBMI270 : public BoschSensorClass {
public:
  FastBMI270(TwoWire& wire = Wire1) : BoschSensorClass(wire) {}

protected:
  int8_t configure_sensor(struct bmi2_dev *dev) override {
    uint8_t sens_list[2] = { BMI2_ACCEL, BMI2_GYRO };

    struct bmi2_int_pin_config int_pin_cfg;
    int_pin_cfg.pin_type = BMI2_INT1;
    int_pin_cfg.int_latch = BMI2_INT_NON_LATCH;
    int_pin_cfg.pin_cfg[0].lvl = BMI2_INT_ACTIVE_HIGH;
    int_pin_cfg.pin_cfg[0].od = BMI2_INT_PUSH_PULL;
    int_pin_cfg.pin_cfg[0].output_en = BMI2_INT_OUTPUT_ENABLE;
    int_pin_cfg.pin_cfg[0].input_en = BMI2_INT_INPUT_DISABLE;

    struct bmi2_sens_config sens_cfg[2];
    sens_cfg[0].type = BMI2_ACCEL;
    sens_cfg[0].cfg.acc.bwp = BMI2_ACC_NORMAL_AVG4;
    sens_cfg[0].cfg.acc.odr = BMI2_ACC_ODR_400HZ;
    sens_cfg[0].cfg.acc.filter_perf = BMI2_PERF_OPT_MODE;
    sens_cfg[0].cfg.acc.range = BMI2_ACC_RANGE_4G;

    sens_cfg[1].type = BMI2_GYRO;
    sens_cfg[1].cfg.gyr.filter_perf = BMI2_PERF_OPT_MODE;
    sens_cfg[1].cfg.gyr.bwp = BMI2_GYR_NORMAL_MODE;
    sens_cfg[1].cfg.gyr.odr = BMI2_GYR_ODR_400HZ;
    sens_cfg[1].cfg.gyr.range = BMI2_GYR_RANGE_2000;
    sens_cfg[1].cfg.gyr.ois_range = BMI2_GYR_OIS_2000;

    int8_t rslt = bmi2_set_int_pin_config(&int_pin_cfg, dev);
    if (rslt != BMI2_OK) return rslt;

    rslt = bmi2_map_data_int(BMI2_DRDY_INT, BMI2_INT1, dev);
    if (rslt != BMI2_OK) return rslt;

    rslt = bmi2_set_sensor_config(sens_cfg, 2, dev);
    if (rslt != BMI2_OK) return rslt;

    return bmi2_sensor_enable(sens_list, 2, dev);
  }
};

FastBMI270 fastIMU(Wire1);

int32_t offsetGX_raw = 0, offsetGY_raw = 0, offsetGZ_raw = 0;

static inline int16_t clampInt16(int32_t v) {
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return (int16_t)v;
}

// Lê STATUS (0x03) + AUX (0x04..0x0B) + ACC (0x0C..0x11) + GYR (0x12..0x17) em 1 burst
bool readImuBurst(int16_t &ax, int16_t &ay, int16_t &az,
                  int16_t &gx, int16_t &gy, int16_t &gz) {
  Wire1.beginTransmission(BMI270_ADDR);
  Wire1.write(REG_STATUS);
  if (Wire1.endTransmission(false) != 0) {
    return false;
  }

  if (Wire1.requestFrom(BMI270_ADDR, BURST_LEN) != BURST_LEN) {
    return false;
  }

  uint8_t raw[BURST_LEN];
  for (uint8_t i = 0; i < BURST_LEN; i++) {
    raw[i] = Wire1.read();
  }

  // Só aceita a amostra se tanto acelerômetro quanto giroscópio estiverem prontos
  if ((raw[0] & DRDY_ACC_GYR_MASK) != DRDY_ACC_GYR_MASK) {
    return false;
  }

  // Offset 9 = 0x0C (ACC_X_LSB) .. Offset 20 = 0x17 (GYR_Z_MSB)
  ax = (int16_t)((raw[10] << 8) | raw[9]);
  ay = (int16_t)((raw[12] << 8) | raw[11]);
  az = (int16_t)((raw[14] << 8) | raw[13]);
  gx = (int16_t)((raw[16] << 8) | raw[15]);
  gy = (int16_t)((raw[18] << 8) | raw[17]);
  gz = (int16_t)((raw[20] << 8) | raw[19]);

  return true;
}

void calibrarGiroscopio(int amostras = 800) {
  digitalWrite(LED_BUILTIN, HIGH);
  delay(500);

  int64_t sx = 0, sy = 0, sz = 0;
  int lidas = 0;
  int16_t ax, ay, az, gx, gy, gz;

  while (lidas < amostras) {
    if (readImuBurst(ax, ay, az, gx, gy, gz)) {
      sx += gx;
      sy += gy;
      sz += gz;
      lidas++;
    }
  }

  offsetGX_raw = (int32_t)(sx / amostras);
  offsetGY_raw = (int32_t)(sy / amostras);
  offsetGZ_raw = (int32_t)(sz / amostras);
  digitalWrite(LED_BUILTIN, LOW);
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);
  while (!Serial);

  if (!fastIMU.begin(BOSCH_ACCELEROMETER_ONLY)) {
    Serial.println("Erro ao iniciar a IMU");
    while (1);
  }

  Wire1.setClock(400000);
  calibrarGiroscopio(800);
}

void loop() {
  static uint32_t lastSampleUs = 0;

  // Evita saturar o barramento I2C antes de ~2,1 ms (período alvo = 2,5 ms)
  if ((uint32_t)(micros() - lastSampleUs) < 2100) {
    return;
  }

  int16_t ax, ay, az, gx, gy, gz;
  if (readImuBurst(ax, ay, az, gx, gy, gz)) {
    uint32_t ts_us = micros();
    lastSampleUs = ts_us;

    gx = clampInt16((int32_t)gx - offsetGX_raw);
    gy = clampInt16((int32_t)gy - offsetGY_raw);
    gz = clampInt16((int32_t)gz - offsetGZ_raw);

#if USE_BINARY_OUTPUT
    ImuPacket pkt;
    pkt.header = 0xAA55;
    pkt.ts_us  = ts_us;
    pkt.ax = ax; pkt.ay = ay; pkt.az = az;
    pkt.gx = gx; pkt.gy = gy; pkt.gz = gz;
    Serial.write((const uint8_t*)&pkt, sizeof(pkt));
#else
    char buf[72];
    int n = snprintf(buf, sizeof(buf), "%lu,%d,%d,%d,%d,%d,%d\n",
                     (unsigned long)ts_us, ax, ay, az, gx, gy, gz);
    Serial.write(buf, n);
#endif
  }
}