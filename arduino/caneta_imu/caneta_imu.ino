#include "Arduino_BMI270_BMM150.h"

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

float offsetGX = 0.0f, offsetGY = 0.0f, offsetGZ = 0.0f;

int appendFloat(char* dst, float val, int casas) {
  int pos = 0;
  if (val < 0.0f) {
    dst[pos++] = '-';
    val = -val;
  }
  long mult = (casas == 4) ? 10000L : 100L;
  long escalado = (long)(val * mult + 0.5f);
  long inteiro = escalado / mult;
  long frac = escalado % mult;
  if (casas == 4) {
    pos += sprintf(dst + pos, "%ld.%04ld", inteiro, frac);
  } else {
    pos += sprintf(dst + pos, "%ld.%02ld", inteiro, frac);
  }
  return pos;
}

void calibrarGiroscopio(int amostras = 800) {
  digitalWrite(LED_BUILTIN, HIGH);
  delay(500);

  float sx = 0.0f, sy = 0.0f, sz = 0.0f;
  int lidas = 0;

  while (lidas < amostras) {
    if (fastIMU.gyroscopeAvailable()) {
      float x, y, z;
      fastIMU.readGyroscope(x, y, z);
      sx += x;
      sy += y;
      sz += z;
      lidas++;
    }
  }

  offsetGX = sx / amostras;
  offsetGY = sy / amostras;
  offsetGZ = sz / amostras;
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

  Serial.print("Taxa Acelerometro = ");
  Serial.print(fastIMU.accelerationSampleRate());
  Serial.println(" Hz");

  Serial.print("Taxa Giroscopio = ");
  Serial.print(fastIMU.gyroscopeSampleRate());
  Serial.println(" Hz");

  calibrarGiroscopio(800);
}

void loop() {
  if (fastIMU.accelerationAvailable() && fastIMU.gyroscopeAvailable()) {
    unsigned long ts_us = micros();
    float ax, ay, az;
    float gx, gy, gz;

    fastIMU.readAcceleration(ax, ay, az);
    fastIMU.readGyroscope(gx, gy, gz);

    gx -= offsetGX;
    gy -= offsetGY;
    gz -= offsetGZ;

    char buf[120];
    int n = 0;
    n += sprintf(buf + n, "t:%lu\t", ts_us);
    n += sprintf(buf + n, "ax:"); n += appendFloat(buf + n, ax, 4); buf[n++] = '\t';
    n += sprintf(buf + n, "ay:"); n += appendFloat(buf + n, ay, 4); buf[n++] = '\t';
    n += sprintf(buf + n, "az:"); n += appendFloat(buf + n, az, 4); buf[n++] = '\t';
    n += sprintf(buf + n, "gx:"); n += appendFloat(buf + n, gx, 2); buf[n++] = '\t';
    n += sprintf(buf + n, "gy:"); n += appendFloat(buf + n, gy, 2); buf[n++] = '\t';
    n += sprintf(buf + n, "gz:"); n += appendFloat(buf + n, gz, 2); buf[n++] = '\n';

    Serial.write(buf, n);
  }
}
